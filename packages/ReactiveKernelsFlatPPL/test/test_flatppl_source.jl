# Share the compiled programs across test modules. The file runner keeps this
# module when selecting just one of the test sets below.
module FlatPPLValues
include("flatppl_target.jl")
end

module FlatPPLSourceTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate, scan

@kernel indexed(x, i) = value = x[i]
@kernel guarded(x, i, fallback) = value = i > 0 ? x[i] : fallback
@kernel grouped(x, a, b, g) = begin
    mu = plate(eachindex(x)) do i
        a + x[i] * b[g[i]]
    end
end
@kernel trajectory(x, a, b) = begin
    mu = scan(2:length(x); init=a, include_init=true) do carry, t
        y = carry * b + x[t]
        (y, y)
    end
end

response(x, a, b) = a + b * (-expm1(-x))
recurses(x) = recurses(x)
@kernel invalid_helper(x) = y = recurses(x)
@kernel cells(x, a, b, groups) = begin
    y = plate(collect(eachindex(x))) do i
        response(vec(x)[i], a, b[vec(groups)[i]])
    end
end
@kernel lagged(x, a, b) = begin
    y = scan(2:length(x); init=a, include_init=true) do carry, t
        z = response(carry, x[t - 1], b)
        (z, z)
    end
end
@kernel lag_index(x, t) = y = x[t - 1]
const prepared_path = RK.prepare(trajectory; want=:mu)
@kernel apply_path(x, a, b) = y = prepared_path(x, a, b)
@kernel centered(x) = y = x .- sum(x) / length(x)
@kernel nested(x, group, rows) = y = x[group[rows]]
@kernel totals(x) = begin
    y = plate(x) do values
        sum(values)
    end
end

function predictor(offset)
    helper = RK.compile_helper(:(shift(x) = tanh(x + offset));
                               mod=@__MODULE__, bindings=(; offset))
    @kernel shifted(x) = mu = helper.(x)
end

@testset "FlatPPL source from a spec or a selected plan" begin
    data = (x=[0.2, 0.3], i=[2, 1, 2])
    src = RK.flatppl_source(indexed, data)
    @test src.dims == (3,)
    @test src.inputs == [:x, :i]
    @test evaluate(src, data) == data.x[data.i]
    @test src.text == "kernel(port1, port2) = port1[port2]"
    @test string(src) == src.text
    @test isempty(src.constants)
    @test src((i="bound.i", x="point.x")) == "kernel(point.x, bound.i)"
    @test RK.flatppl_source(RK.plan(indexed), data).text == src.text
    reversed = RK.flatppl_source(indexed, Dict(pairs(data)); have=(:i, :x), want=:value)
    @test reversed.inputs == [:i, :x]
    @test reversed(Dict(:x=>"point.x", :i=>"bound.i")) == "kernel(bound.i, point.x)"
    @test evaluate(reversed, data) == data.x[data.i]
    @test_throws "expected one output" RK.flatppl_source(indexed, data; want=(:x, :value))
    @test RK.flatppl_source(indexed, (x=data.x, i=1); want=:value).dims == ()
    @test_throws "missing input" RK.flatppl_source(indexed, (; x=data.x))
    @test_throws "missing FlatPPL expression" src((; x="point.x"))
    @test_throws "expected FlatPPL source text" src(data)
    @test_throws "invalid name" RK.flatppl_source(indexed, data; name="bad name")
    @test_throws "matrix indexing" RK.flatppl_source(indexed, (x=ones(2, 2), i=1))
end

@testset "FlatPPL helpers and iteration retain one body on rebinding" begin
    short, long = [0.2, 0.3, 0.8], sin.(1:61)
    small = RK.flatppl_source(predictor(0.35), (; x=short); name=:score)
    large = RK.flatppl_source(predictor(-0.15), (; x=long); name=:score)
    @test small.text == large.text
    @test small.constants == ["score_c1" => 0.35]
    @test large.constants == ["score_c1" => -0.15]
    @test occursin("bound.score_c1", small.text)
    @test count("tanh(", small.text) == 1

    effects(x, b, g) = RK.flatppl_source(grouped, (; x, a=0.1, b, g))
    grouped_cells = effects(short, [0.4, -0.2], [2, 1, 2])
    @test grouped_cells.dims == (3,)
    @test grouped_cells.text == effects(long, ones(5), mod1.(1:61, 5)).text
    @test occursin(".*", grouped_cells.text)
    @test_throws "index outside" effects(short, [0.4, -0.2], [2, 3, 2])

    path(x) = RK.flatppl_source(trajectory, (; x, a=0.1, b=0.75))
    @test path(short).dims == (3,)
    @test path(short).text == path(long).text
    @test RK.flatppl_source(apply_path, (x=short, a=0.1, b=0.75)).text == path(short).text
    @test count("scan(", path(short).text) == 1
    @test_throws "empty scan" path([0.1])
end

@testset "Sums and nested one-based positions" begin
    x = [0.25, 0.75]
    @test occursin("sum(port1) / lengthof(port1)", RK.flatppl_source(centered, (; x)).text)
    select(group, rows) = RK.flatppl_source(nested, (; x, group, rows))
    @test occursin("port1[port2[port3]]", select([2, 1], [1, 2, 1]).text)
    @test_throws "index outside" select([1, 2], [0, 1])
    @test_throws "index outside" select([1, 3], [2, 1])

    groups = [x, Float64[], [-0.3]]
    @test RK.prepare(totals)(groups) == [1.0, 0.0, -0.3]
    @test RK.flatppl_segments(groups) ==
          (values=[0.25, 0.75, 0.0, -0.3], starts=[1, 0, 2, 1], ends=[2, 3, 4])
    emit(values) = RK.flatppl_source(totals, (x=values,))
    src = emit(groups)
    @test evaluate(src, (x=RK.flatppl_segments(groups),)) == [1.0, 0.0, -0.3]
    @test src.dims == (3,)
    @test count("scan(", src.text) == 1
    @test occursin("ifelse(data.starts[i] == 0, state, 0.0)", src.text)
    @test src.text == emit(fill(Float64[], 17)).text == emit([sin.(1:100)]).text
    @test_throws "empty outer column" emit(Vector{Float64}[])
end

@testset "Ordinary helpers in a plate and a lagged scan" begin
    x = [0.2, 0.3, 0.8]
    cell = RK.flatppl_source(cells, (; x, a=0.1, b=[0.6, 0.7], groups=[2, 1, 2]))
    @test cell.dims == (3,)
    @test occursin("kernel_helper1.(", cell.text)
    @test count("expm1(", cell.text) == 1
    @test_throws "recursive helper" RK.flatppl_source(invalid_helper, (x=0.3,))
    path(v) = RK.flatppl_source(lagged, (x=v, a=0.1, b=0.7))
    @test path(x).text == path(sin.(1:61)).text
    @test count("scan(", path(x).text) == 1
    @test occursin("[(item - 1)]", path(x).text)
    @test_throws "index outside" RK.flatppl_source(lag_index, (; x, t=1))
end

check_width(x, n) = length(x) == n ? nothing : throw(DimensionMismatch("width"))
@kernel checked(x) = y = x[1]
RK.input_check!(checked, :x, check_width, :x, 2)
@kernel same_width(x, ref) = begin
    width = length(ref)
    last_value = x[width]
end
RK.input_check!(same_width, :x, check_width, :x, :width)

@testset "Index and control flow boundaries" begin
    x = [0.2, 0.3]
    @test RK.flatppl_source(checked, (; x)).dims == ()
    @test_throws DimensionMismatch RK.flatppl_source(checked, (; x=[0.2]))
    sized(ref) = RK.flatppl_source(same_width, (; x, ref); want=:last_value)
    @test occursin("lengthof(port2)", sized(copy(x)).text)
    @test_throws DimensionMismatch sized([0.3])
    for i in ([0], [3])
        @test_throws "index outside" RK.flatppl_source(indexed, (; x, i))
    end
    # Native evaluation skips an invalid read. So must the emitted gather.
    @test RK.prepare(guarded)(x, 0, 0.7) == 0.7
    d = (; x, i=0, fallback=0.7)
    src = RK.flatppl_source(guarded, d)
    @test evaluate(src, d) == 0.7
    @test occursin("port1[ifelse(", src.text)
    @test_throws "empty input" RK.flatppl_source(indexed, (x=Float64[], i=1))
end

include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "called_input_checks.jl"))
@testset "Called kernels check their inputs" begin
    data = CalledInputChecks.data
    for (name, (spec, expected)) in pairs(CalledInputChecks.kernels)
        name === :branch && continue    # FlatPPL refuses a check that one arm alone runs.
        source(data) = RK.flatppl_source(spec, data; want=:y)
        @testset "$name" begin
            @test evaluate(source(data), data) ≈ expected
            @test_throws r"X must have n entries" source(merge(data, (; n=9)))
            @test_throws r"X must have n entries" source(merge(data, (; X=[1.0, 2.0, 3.0, 4.0])))
        end
    end
end

end

module FlatPPLMoreTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate

@kernel affine_pair(a, b, x) = begin
    pair = (a, b)
    intercept = pair[1]
    slope = pair[2]
    mu = intercept .+ slope .* (x .* x)
end
@kernel choose(a, b, position) = y = (a, b)[position]
@kernel third(a, b) = y = (a, b)[3]
@kernel project(X, b) = y = X * b
rk_cholesky_lower(X) = X
@kernel same_name(X, b) = y = rk_cholesky_lower(X) * b
@kernel actual_factor(X, b) = y = RK.rk_cholesky_lower(X) * b
column(x::AbstractVector) = x
column(x::Float64) = -x
@kernel whole_column(x) = y = column(x)
@kernel elementwise(x) = y = column.(x)
pick(x::Vector) = x[1]
pick(x::SubArray) = x[2]
@kernel view_reader(x) = y = pick(view(x, 1:2))
@kernel copy_reader(x) = y = pick(collect(view(x, 1:2)))
@kernel packed(x, offset, n) = y = view(x, (offset + 1):(offset + n))
@kernel stride(x, offset, step, i) = y = x[offset + step * i]

require_scalar(x::Number, message::Symbol) = x
require_scalar(x, message::Symbol) = throw(ArgumentError(string(message)))
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(require_scalar), args)
    v, message = args
    v isa ReactiveKernelsFlatPPL._FlatPPL.Term && (v.n === nothing || v.mapped) && return v
    throw(ArgumentError(string(message)))
end
@kernel number(x) = y = require_scalar(x, :scalar_required)

# The whole-vector method is a reduction. Its translation would be wrong
# inside a broadcast, where the package's scalar method applies instead.
link(x::AbstractVector) = sum(x)
link(x::Float64) = x >= 0 ? inv(1 + exp(-x)) : exp(x) / (1 + exp(x))
link(x::Int) = x
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(link), args)
    x = only(args)
    x isa ReactiveKernelsFlatPPL._FlatPPL.Term && x.element === Float64 && !x.mapped || return nothing
    x.n === nothing && return ReactiveKernelsFlatPPL._FlatPPL.Term("invlogit($x)", Float64)
    ReactiveKernelsFlatPPL._FlatPPL.Term("sum($x)", Float64)
end
@kernel direct_link(x) = y = link(x)
@kernel dotted_link(x) = y = link.(x)
@kernel shifted_link(x, a) = y = a .+ link.(x)
@kernel cell_link(x) = begin
    y = plate(x) do v
        link.(v)
    end
end

@testset "Package translations use scalar arguments in a broadcast" begin
    emit(k, x) = RK.flatppl_source(k, (; x))
    x = [-1000.0, 0.0, 1000.0]
    @test emit(direct_link, x).text == "kernel(port1) = sum(port1)"
    @test emit(direct_link, 0.5).text == "kernel(port1) = invlogit(port1)"
    src = emit(dotted_link, x)
    @test src.text == "kernel_helper1(arg1) = invlogit(arg1)\nkernel(port1) = kernel_helper1.(port1)"
    @test src.text == emit(cell_link, x).text
    @test endswith(emit(dotted_link, 0.5).text, "kernel_helper1(port1)")
    @test RK.prepare(dotted_link)(x) == [0.0, 0.5, 1.0]
    @test evaluate(src, (; x)) == [0.0, 0.5, 1.0]
    for n in (1, 3, 5001)
        rebound = emit(dotted_link, zeros(n))
        @test rebound.dims == (n,)
        @test rebound.text == src.text
    end
    shifted = RK.flatppl_source(shifted_link, (; x, a=0.5))
    @test endswith(shifted.text, "(port2 .+ kernel_helper1.(port1))")
    @test shifted.dims == (3,)
    @test_throws "unequal vector lengths" RK.flatppl_source(shifted_link, (; x, a=zeros(2)))
    # Returning nothing leaves the Int method to the ordinary source reader.
    @test evaluate(emit(dotted_link, [1, 2]), (x=[1, 2],)) == [1, 2]
end

# `a .< b .< c` compares entry by entry (snag `jax-and-cpp-sour-45e4ef5c`).
@kernel between(x, b) = y = ifelse.(0.0 .< x .< b, x .* x, 3 .* x)
@kernel between_joined(x, b) = y = ifelse.((0.0 .< x) .& (x .< b), x .* x, 3 .* x)
@kernel between_computed(x, b) = y = ifelse.(1.0 .< exp.(x) .<= b, x .* x, 3 .* x)
@kernel between_mixed(x, b) = y = ifelse.(0.0 < b .< x, x .* x, 3 .* x)
@testset "A dotted chain of comparisons" begin
    data = (x=[-1.0, 0.5, 2.5], b=2.0)
    source(k) = RK.flatppl_source(k, data)
    @test source(between).text == source(between_joined).text
    for k in (between, between_computed, between_mixed)
        @test evaluate(source(k), data) == RK.prepare(k)(data.x, data.b)
    end
end

@testset "Structural tuples, whole-array helpers and matrix products" begin
    x = sin.(1:3)
    pair(v) = RK.flatppl_source(affine_pair, (a=0.25, b=-0.2, x=v); want=:mu)
    @test pair(x).dims == (3,)
    @test pair(x).text == pair(sin.(1:23)).text
    @test occursin("port1 .+ (port2 .* (port3 .* port3))", pair(x).text)
    @test_throws "tuple index must be a literal" RK.flatppl_source(choose, (a=0.25, b=-0.2, position=1))
    @test_throws "index outside tuple" RK.flatppl_source(third, (a=0.25, b=-0.2))
    @test evaluate(RK.flatppl_source(whole_column, (; x)), (; x)) == x
    @test occursin("(-arg1)", RK.flatppl_source(elementwise, (; x)).text)
    @test endswith(RK.flatppl_source(view_reader, (; x)).text, "[2]")
    @test endswith(RK.flatppl_source(copy_reader, (; x)).text, "[1]")
    data = (X=reshape(sin.(1:6),3,2), b=[0.1,-0.3])
    src = RK.flatppl_source(project, data)
    @test src.dims == (3,)
    @test src.text == "kernel(port1, port2) = (port1 * port2)"
    @test evaluate(src, data) ≈ data.X * data.b
    @test src.text == RK.flatppl_source(project, (X=ones(23,5), b=ones(5))).text
    @test src.text == RK.flatppl_source(same_name, data).text
    @test_throws "incompatible matrix" RK.flatppl_source(project, (X=data.X, b=x))
    @test_throws "empty input" RK.flatppl_source(project, (X=zeros(0,2), b=data.b))
    @test_throws "rk_cholesky_lower throws" RK.flatppl_source(actual_factor, (X=[4.0 0.0;1.0 2.0], b=data.b))
    window(offset,n) = RK.flatppl_source(packed, (; x, offset, n))
    @test window(0, 3).dims == (3,)
    @test window(0, 3).text == window(1, 2).text
    @test_throws "index outside" window(1,3)
    @test_throws "empty scan" window(1,0)
    @test RK.flatppl_source(stride, (; x, offset=4, step=-1, i=3)).dims == ()
    @test_throws "index outside" RK.flatppl_source(stride, (; x, offset=4, step=-1, i=4))
    @test_throws OverflowError RK.flatppl_source(stride, (; x, offset=2, step=typemax(Int), i=2))
    @test evaluate(RK.flatppl_source(number, (x=2.0,)), (x=2.0,)) == 2.0
    @test_throws "scalar_required" RK.flatppl_source(number, (; x))
end
end

module FlatPPLRegionTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate, scan

@kernel smooth(x::Float64) = y = tanh(x)
@kernel nested(x) = begin
    totals = plate(x) do a
        smooth(a)
    end
end
@kernel forscan(x, init) = begin
    trajectory = scan(x; init=init) do prev, v
        term = smooth(v)
        z = prev + term
        (z, z)
    end
end
@kernel ignored(x::Float64, b::Float64) = z = x
@kernel check_unused(x, b) = begin
    y = plate(x, b) do a, unused
        ignored(a, unused)
    end
end
@kernel guarded(x) = begin
    y = plate(x) do a
        a > 0.0 ? sqrt(a) : a
    end
end
@kernel series(a, b, base, coef) = begin
    y = scan(a, b; init=base, include_init=true) do prev, x, v
        z = prev * v + x * coef
        (z, z)
    end
end
@kernel group_sum(groups) = begin
    y = plate(groups) do x
        sum(x .* x)
    end
end
@kernel unsafe(groups) = begin
    y = plate(groups) do x
        sum(exp.(x))
    end
end
@kernel two(groups, other) = begin
    y = plate(groups, other) do x, y
        sum(x .* y)
    end
end

@testset "Typed calls in plates and scans preserve argument contracts" begin
    x = sin.(1:3)
    @test RK.flatppl_source(nested, (; x)).text == "kernel(port1) = tanh.(port1)"
    @test occursin("tanh(item)", RK.flatppl_source(forscan, (; x, init=0.1)).text)
    @test RK.flatppl_source(check_unused, (; x, b=x)).dims == (3,)
    @test_throws MethodError RK.prepare(check_unused)(x, [1,2,3])
    @test_throws "authored argument b requires Float64" RK.flatppl_source(
        check_unused, (; x, b=[1,2,3]))
    xs = [-1.0, 0.0, 4.0]
    @test RK.prepare(guarded)(xs) == [-1.0, 0.0, 2.0]
    root = RK.flatppl_source(guarded, (x=xs,))
    @test evaluate(root, (x=xs,)) == [-1.0, 0.0, 2.0]
    @test occursin("sqrt.(ifelse.(", root.text)
    @test root.text == RK.flatppl_source(guarded, (x=ones(31),)).text
end

@testset "An aligned scan retains one step and checks every sequence" begin
    path(n) = RK.flatppl_source(series, (a=sin.(1:n), b=cos.(1:n), base=0.3, coef=0.61))
    src = path(3)
    @test src.dims == (4,)
    @test src.text == path(1).text == path(23).text
    @test count("scan(", src.text) == 1
    @test occursin("state * ctx.arg3[item]", src.text)
    @test occursin("ctx.arg2[item] * ctx.arg4", src.text)
    @test occursin("cat([port3], scan(", src.text)
    @test_throws "unequal vector lengths" RK.flatppl_source(series,
        (a=[1.0], b=[1.0,2.0], base=0.3, coef=0.61))
end

@testset "A ragged sum of squares preserves empty cells" begin
    groups = [[0.2,0.4], Float64[], [-0.1]]
    src = RK.flatppl_source(group_sum, (; groups))
    @test RK.prepare(group_sum)(groups) ≈ [0.2, 0.0, 0.01]
    packed = (groups=RK.flatppl_segments(groups),)
    @test evaluate(src, packed) ≈ [0.2, 0.0, 0.01]
    @test src.dims == (3,)
    @test src.text == RK.flatppl_source(group_sum, (groups=[Float64[]],)).text
    @test count("scan(", src.text) == 1
    @test occursin("data.values[i] * data.values[i]", src.text)
    # exp of the padding zero is one, so the sum has to leave it out.
    outside = RK.flatppl_source(unsafe, (; groups))
    @test outside.dims == (3,)
    @test occursin("ifelse(data.starts[i] == 2, 0.0, data.values[i])", outside.text)
    @test RK.prepare(unsafe)(groups)[2] == 0.0
    @test evaluate(outside, packed)[2] == 0.0
    @test RK.flatppl_source(two, (; groups, other=groups)).dims == (3,)
    # Julia cannot broadcast cells of two and three entries either.
    other = [[0.1,0.2,0.3], Float64[], [0.5]]
    @test_throws DimensionMismatch RK.prepare(two)(groups, other)
    @test_throws "unaligned ragged inputs" RK.flatppl_source(two, (; groups, other))
end

end

module FlatPPLRowTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel single(tau, r) = y = tau[r, :]
@kernel take_rows(tau, group) = begin
    y = plate(eachindex(group)) do i
        tau[group[i], :]
    end
end
@kernel direct(tau, group) = begin
    y = plate(group) do r
        tau[r, :]
    end
end

@testset "Matrix rows retain the one-based group order and the full second axis" begin
    tau = reshape(sin.(1:8), 2, 4)
    group = [1,2,1]
    src = RK.flatppl_source(take_rows, (; tau, group))
    @test src.dims == (3,4)
    @test src.text == RK.flatppl_source(take_rows,
        (tau=ones(5,3), group=mod1.(1:23,5))).text
    @test RK.flatppl_source(direct, (; tau, group)).text == "kernel(port1, port2) = port1[port2, :]"
    @test RK.prepare(take_rows)(tau, group) == [tau[r, :] for r in group]
    @test evaluate(src, (; tau, group)) == tau[group, :]
    @test RK.flatppl_source(single, (; tau, r=2)).dims == (4,)
    @test_throws "row index outside" RK.flatppl_source(single, (; tau, r=0))
    @test_throws "row index outside" RK.flatppl_source(take_rows, (; tau, group=[1,3]))
end

end

module FlatPPLReshapeTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel matrix(x, m, k) = y = reshape(x, m, k)
@kernel packed(u, offset, m, k) = begin
    raw::AbstractVector{Float64} = Base.view(u, (offset + 1):(offset + m*k))
    y::AbstractMatrix{Float64} = reshape(raw, m, k)
end
@kernel product(u, offset, m, k, b) = begin
    A = reshape(view(u, (offset + 1):(offset + m*k)), m, k)
    y = A * b
end
@kernel pointwise(x, m, k) = begin
    a = reshape(x, m, k)
    squares = plate(a) do v
        v * v
    end
    total = sum(squares)
end
@kernel mismatched(x, m, k) = begin
    a = reshape(x, m, k)
    b = reshape(x, k, m)
    y = plate(a, b) do v, w
        v + w
    end
end
@kernel mixed(x, m, k) = begin
    a = reshape(x, m, k)
    y = plate(a, x) do v, w
        v + w
    end
end

pick(x::Matrix) = vec(x)[1]
pick(x::Base.ReshapedArray) = vec(x)[2]
@kernel dispatch(x, m, k) = y = pick(reshape(x, m, k))
@kernel dispatch_view(x, m, k) = y = pick(reshape(view(x, 1:length(x)), m, k))

@testset "Column-major matrices retain their packed vector and both axes" begin
    x = collect(1.0:6.0)
    data = (; x, m=2, k=3)
    src = RK.flatppl_source(matrix, data)
    @test src.dims == (2,3)
    @test src.text == "kernel(port1, port2, port3) = colstack(splitblocks(port1, port2))"
    @test RK.prepare(matrix)(x, 2, 3) == [1 3 5; 2 4 6]
    @test evaluate(src, data) == [1 3 5; 2 4 6]
    @test endswith(RK.flatppl_source(dispatch, data).text, "[1]")
    @test endswith(RK.flatppl_source(dispatch_view, data).text, "[2]")
    @test RK.prepare(dispatch_view)(x, 2, 3) == 2.0
    @test evaluate(RK.flatppl_source(dispatch_view, data), data) == 2.0
    @test RK.flatppl_source(pointwise, data; want=:squares).dims == (2,3)
    @test RK.prepare(pointwise; want=:squares)(x, 2, 3) == [1 9 25; 4 16 36]
    @test evaluate(RK.flatppl_source(pointwise, data; want=:squares), data) == [1 9 25; 4 16 36]
    @test RK.flatppl_source(pointwise, data; want=:total).text ==
          "kernel(port1, port2, port3) = sum((port1 .* port1))"
    @test_throws "unequal matrix plate axes" RK.flatppl_source(mismatched, data)
    # A vector is one column, so its length must match the rows.
    @test_throws "unequal matrix plate axes" RK.flatppl_source(mixed, data)
    @test_throws "invalid reshape" RK.flatppl_source(matrix, (; x, m=0, k=3))
    @test_throws "invalid reshape" RK.flatppl_source(matrix, (; x, m=-2, k=-3))
    @test_throws "incompatible reshape" RK.flatppl_source(matrix, (; x, m=2, k=2))
    @test_throws OverflowError RK.flatppl_source(matrix, (; x, m=typemax(Int), k=2))
    integers = RK.flatppl_source(matrix, (x=collect(1:6), m=2, k=3))
    @test integers.dims == (2,3)
    @test integers.text == src.text
    @test_throws "real or integer vector" RK.flatppl_source(matrix, (x=trues(6), m=2, k=3))
    sources = String[]
    for (m,k,offset) in ((3,1,1), (2,3,2), (23,3,4))
        u = sin.(1:(offset + m*k + 1))
        args = (; u, offset, m, k)
        mat = RK.flatppl_source(packed, args)
        @test mat.dims == (m,k)
        @test RK.prepare(packed)(u, offset, m, k) == reshape(u[offset+1:offset+m*k], m, k)
        @test evaluate(mat, args) == reshape(u[offset+1:offset+m*k], m, k)
        @test RK.flatppl_source(product, (; args..., b=ones(k))).dims == (m,)
        push!(sources, mat.text)
    end
    @test all(==(first(sources)), sources)
    @test_throws "index outside" RK.flatppl_source(packed, (u=x, offset=1, m=2, k=3))
end

end

module FlatPPLPackedScaleTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel

@kernel crossed(x, p, n) = begin
    start = ((2 + p) + 1) + 1
    stop = start + (n - 1)
    raw = view(x, start:stop)
    y = reshape(raw, n, 1)
end
@kernel firstblock(x, n) = y = view(x, 3:(2 + n))
@kernel direct(x, p, n) = y = view(x, (p + 1):(p + n))
@kernel different(x, p, q, n) = y = view(x, (p + 1):(q + n))
@kernel other_step(x, p, n, k) = y = view(x, p:(p + (n - k)))

@testset "Packed range lengths follow checked operands" begin
    x = sin.(1:11)
    p, n = 2, 4
    src = RK.flatppl_source(crossed, (; x, p, n); want=:y)
    @test src.dims == (4,1)
    @test occursin("zeros(port3)", src.text)
    @test occursin("(2 + port2)", src.text)
    @test RK.prepare(crossed; want=:y)(x, p, n) == reshape(x[6:9], 4, 1)
    @test evaluate(src, (; x, p, n)) == reshape(x[6:9], 4, 1)
    @test src.text == RK.flatppl_source(crossed, (x=sin.(1:26), p=1, n=22); want=:y).text
    @test occursin("zeros(port2)", RK.flatppl_source(firstblock, (; x, n)).text)
    @test occursin("zeros(port3)", RK.flatppl_source(direct, (; x, p, n)).text)
    # Equal input values do not identify two ports. A supplied 1 is
    # likewise a runtime operand and must survive the next binding.
    distinct = RK.flatppl_source(different, (; x, p, q=p, n))
    @test occursin("(port3 + port4) - (port2 + 1) + 1", distinct.text)
    @test distinct.text == RK.flatppl_source(different, (; x, p, q=3, n)).text
    @test occursin("(port3 - port4)", RK.flatppl_source(other_step, (; x, p, n, k=1)).text)
    @test_throws "index outside" RK.flatppl_source(crossed, (; x, p, n=7); want=:y)
    @test_throws "empty scan" RK.flatppl_source(crossed, (; x, p, n=0); want=:y)
    @test_throws "positive index" RK.flatppl_source(direct, (; x, p=-1, n))
    @test_throws OverflowError RK.flatppl_source(crossed, (; x, p=typemax(Int), n); want=:y)
end

@kernel scaled(x, p, m, k, tau) = begin
    start = p + 1
    stop = start + (m*k - 1)
    mat = reshape(view(x, start:stop), m, k)
    y = mat .* tau[1]
end
@kernel reversed(x, p, m, k, tau) =
    y = tau[1] .* reshape(view(x, (p+1):(p+m*k)), m, k)
@kernel vector_scale(x, m, k, tau) = y = reshape(x, m, k) .* tau

@testset "A scalar scales each element of a packed matrix" begin
    for spec in (scaled, reversed)
        definitions = String[]
        for (m, k, p) in ((3,1,2), (2,3,1), (23,3,7))
            x = cos.(1:(p + m*k + 1))
            tau = [-0.23]
            src = RK.flatppl_source(spec, (; x, p, m, k, tau); want=:y)
            @test src.dims == (m,k)
            @test evaluate(src, (; x, p, m, k, tau)) == reshape(x[p+1:p+m*k], m, k) .* tau[1]
            @test RK.prepare(spec; want=:y)(x, p, m, k, tau) ==
                  reshape(x[p+1:p+m*k], m, k) .* tau[1]
            push!(definitions, src.text)
        end
        @test all(==(first(definitions)), definitions)
        @test occursin("zeros((port3 * port4))", first(definitions))
        @test occursin(spec === scaled ? ".* port5[1]" : "port5[1] .*", first(definitions))
    end
    @test RK.flatppl_source(vector_scale, (x=ones(3), m=3, k=1, tau=[0.1])).dims == (3,1)
    @test_throws "unequal matrix plate axes" RK.flatppl_source(
        vector_scale, (x=ones(3), m=3, k=1, tau=[0.1,0.2]))
end

end

module FlatPPLMatrixInputTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel grouped(x, m, k, tau) = begin
    z = reshape(x, m, k)
    b = z .* tau[1]
end
@kernel flipped(z, tau) = b = tau[1] .* z
@kernel vector_scale(z, tau) = b = z .* tau
@kernel square_error(a::Float64, b::Float64) = cost = (a-b)*(a-b)
@kernel residual(z, obs) = begin
    costs = plate(z, obs) do a, b
        square_error(a, b)
    end
    score = -sum(costs)
end
@kernel mixed(z, x, m, k) = begin
    other = reshape(x, m, k)
    costs = plate(z, other) do a, b
        (a-b)*(a-b)
    end
end

@testset "Matrix inputs at a constrained cut retain both axes" begin
    cut = RK.plan(grouped; have=(:z, :tau), want=:b)
    programs = String[]
    for (m,k) in ((3,1), (2,3), (1,4), (23,3))
        z = reshape(sin.(1:m*k), m, k)
        obs = reshape(cos.(1:m*k), m, k)
        tau = [-0.8]
        src = RK.flatppl_source(cut, (; z, tau))
        @test src.dims == (m,k)
        @test src.text == "kernel(port1, port2) = (port1 .* port2[1])"
        @test evaluate(RK.flatppl_source(flipped, (; z, tau)), (; z, tau)) == tau[1] .* z
        @test RK.prepare(cut)(z, tau) == z .* tau[1]
        @test evaluate(src, (; z, tau)) == z .* tau[1]
        data = (; z, obs)
        @test RK.flatppl_source(residual, data; want=:costs).dims == (m,k)
        @test RK.prepare(residual; want=:costs)(z, obs) == (z .- obs).^2
        @test evaluate(RK.flatppl_source(residual, data; want=:costs), data) == (z .- obs).^2
        score = RK.flatppl_source(residual, data; want=:score)
        @test score.dims == ()
        @test evaluate(score, data) ≈ -sum(abs2, z .- obs)
        pair = RK.flatppl_source(mixed, (; z, x=vec(obs), m, k); want=:costs)
        @test pair.dims == (m,k)
        @test occursin("port1 .- colstack(splitblocks(port2, port3))", pair.text)
        @test evaluate(pair, (; z, x=vec(obs), m, k)) == (z .- obs).^2
        push!(programs, pair.text)
        @test RK.flatppl_source(vector_scale, (; z, tau)).dims == (m,k)
        # The plate broadcasts its operands. Refuse only what Julia refuses.
        for other in (permutedims(obs), vec(obs))
            fits = size(z,1) == size(other,1) || size(z,1) == 1 || size(other,1) == 1
            fits &= size(z,2) == size(other,2) || size(z,2) == 1 || size(other,2) == 1
            native = RK.prepare(residual; want=:costs)
            if fits
                expected = (z .- other).^2
                @test native(z, other) == expected
                args = (; z, obs=other)
                costs = RK.flatppl_source(residual, args; want=:costs)
                @test costs.dims == size(expected)
                @test evaluate(costs, args) == expected
            else
                @test_throws DimensionMismatch native(z, other)
                @test_throws "unequal matrix plate axes" RK.flatppl_source(
                    residual, (; z, obs=other); want=:score)
            end
        end
    end
    @test all(==(first(programs)), programs)
    @test_throws "empty input" RK.flatppl_source(cut, (z=zeros(2,0), tau=[2.0]))
end

end

module FlatPPLBoundInputTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel

@kernel lookup(labels::AbstractVector{String}, idx, effects) = out = effects[idx]
@kernel live(labels::AbstractVector{String}, idx) = out = labels[idx]
@kernel fixed(labels::AbstractVector{String}) = out = 0.25
@kernel first_value(labels::AbstractVector{String}, x) = out = x[1]
@kernel bycolumn(z,k) = out = view(z,:,k)
@kernel bypacked(x,m,n,k) = out = view(reshape(x,m,n),:,k)
@kernel indexed_column(z,k) = out = z[:, k]
@kernel called_column(z,k) = out = getindex(z, :, k)
@kernel packed_column(x,m,n,k) = out = reshape(x,m,n)[:, k]
pick(x::Vector) = x[1]
pick(x::SubArray) = x[2]
@kernel view_dispatch(z,k) = out = pick(view(z,:,k))
@kernel copy_dispatch(z,k) = out = pick(z[:, k])
@kernel triple(a,b,c) = out = a*b*c
@kernel guarded(x) = out = ifelse((-2.0 <= x) & (x <= 2.0),
    exp.(ifelse((-2.0 <= x) & (x <= 2.0), x, 0.0)), NaN)

@testset "Check every binding and emit only value inputs" begin
    labels = ["b","a","b"]
    idx = [2,1,2]
    effects = [0.2,0.7]
    data = (; labels, idx, effects)
    p = RK.plan(lookup)
    @test !isempty(p.checks)
    @test RK.prepare(p)(labels, idx, effects) == [0.7,0.2,0.7]
    src = RK.flatppl_source(p, data)
    @test src.inputs == [:idx, :effects]
    @test evaluate(src, data) == [0.7, 0.2, 0.7]
    @test src((idx="data.index", effects="point.values")) == "kernel(data.index, point.values)"
    @test RK.flatppl_source(lookup, data; want=:effects).inputs == [:effects]
    @test_throws "unsupported" RK.flatppl_source(lookup, data; want=:labels)
    @test_throws MethodError RK.flatppl_source(p, (; data..., labels=idx))
    @test_throws MethodError RK.flatppl_source(first_value, (labels=idx, x=String[]))
    @test_throws "missing input labels" RK.flatppl_source(p, (; idx, effects))
    @test_throws "unsupported" RK.flatppl_source(live, data)
    constant = RK.flatppl_source(fixed, (; labels))
    @test isempty(constant.inputs)
    @test constant.text == "kernel = bound.kernel_c1"
    @test evaluate(constant, (;)) == 0.25
    @test constant((;)) == "kernel"
    @test_throws MethodError RK.flatppl_source(fixed, (labels=idx,))
end

@testset "Column reads keep the row count and Julia copy or view type" begin
    z = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    src = RK.flatppl_source(bycolumn, (; z, k=2))
    @test src.text == "kernel(port1, port2) = port1[:, port2]"
    @test src.dims == (3,)
    @test RK.prepare(bycolumn)(z, 2) == z[:,2]
    @test evaluate(src, (; z, k=2)) == z[:,2]
    @test endswith(RK.flatppl_source(view_dispatch, (; z, k=1)).text, "[2]")
    @test RK.prepare(view_dispatch)(z, 1) == 3.0
    @test endswith(RK.flatppl_source(copy_dispatch, (; z, k=1)).text, "[1]")
    @test RK.prepare(copy_dispatch)(z, 1) == 1.0
    d = (; z, k=1)
    @test evaluate(RK.flatppl_source(view_dispatch, d), d) == 3.0
    @test evaluate(RK.flatppl_source(copy_dispatch, d), d) == 1.0
    for spec in (indexed_column, called_column)
        column = RK.flatppl_source(spec, (; z, k=2))
        @test column.text == src.text
        @test column.dims == (3,)
        result = RK.prepare(spec)(z, 2)
        @test result == z[:,2]
        @test evaluate(column, (; z, k=2)) == result
        @test result isa Vector{Float64} && !Base.mightalias(result, z)
        @test_throws "column index outside" RK.flatppl_source(spec, (; z, k=0))
        @test_throws "column index outside" RK.flatppl_source(spec, (; z, k=3))
        @test_throws "scalar column" RK.flatppl_source(spec, (; z, k=[1]))
        @test_throws "scalar column" RK.flatppl_source(spec, (; z, k=1.0))
    end
    packed(m,n,k) = RK.flatppl_source(bypacked, (x=sin.(1:m*n), m, n, k))
    @test RK.flatppl_source(packed_column, (x=vec(z), m=3, n=2, k=2)).text == packed(3,2,2).text
    @test packed(2,1,1).text == packed(23,3,2).text
    @test packed(2,1,1).dims == (2,)
    @test_throws "column index outside" packed(2,1,0)
    @test_throws "column index outside" packed(3,2,3)
    @test_throws "scalar column" RK.flatppl_source(bycolumn, (; z, k=[1]))
end

@testset "Real products and eager guarded exponentials" begin
    @test RK.flatppl_source(triple, (a=1.0,b=2.0,c=3.0)).text ==
          "kernel(port1, port2, port3) = ((port1 * port2) * port3)"
    src = RK.flatppl_source(guarded, (x=0.1,))
    @test count("ifelse(", src.text) == 2
    @test occursin("exp(ifelse(", src.text)
    @test occursin("divide(0.0, 0.0)", src.text)
    @test src.text == RK.flatppl_source(guarded, (x=1000.0,)).text
    @test isnan(RK.prepare(guarded)(1000.0))
    @test RK.prepare(guarded)(-2.0) == exp(-2.0)
    @test isnan(evaluate(src, (x=1000.0,)))
    @test evaluate(src, (x=-2.0,)) == exp(-2.0)
end

end

module FlatPPLScopedTests
using ..FlatPPLValues: evaluate

import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate
using Test

@kernel quadratic(x::Float64, center::Float64) = begin
    d::Float64 = x - center
    q::Float64 = d * d
    return q
end

@kernel twice(m, center) = result = (let t = center
    quadratic(tanh(m), t)
end) + (let t = m
    quadratic(t, center)
end)

@kernel distances(xs, centers) = begin
    parts = plate(xs, centers) do x, center
        d = let t = x
            quadratic(t, center)
        end
        d
    end
    total = sum(parts)
end

@kernel normalized(x, m, s) = begin
    q = (x - m) / (s == 0 && x == m ? 1.0 : s)
    weight = log(s)
    total = -0.5 * log(2π) - 0.5 * q^2 - (s == 0 && x != m ? 0.0 : weight)
end
@kernel score(x, m, s) = value = let t = x
    normalized(t, m, s)
end
@kernel deferred(x, y) = value = let t = x
    t == y ? 0.0 : log(t)
end

@testset "Scoped checks cannot change the surrounding bindings" begin
    F = ReactiveKernelsFlatPPL._FlatPPL
    x, y = F.Term("x", Float64), F.Term("y", Int)
    env = Dict{Symbol,Any}(:x => x, :y => y)
    read_scope(ex) = F.expr!(nothing, ex, env, @__MODULE__, (;))
    @test read_scope(:(let x = y, z = x; z end)) === y
    @test env[:x] === x && !haskey(env, :z)
    @test_throws "uninitialized local" read_scope(:(let; t = t; t end))
    @test_throws "reassignment" read_scope(:(let; x = y; x end))
    # A name the body declares is its own, and has no value before it is given one.
    @test read_scope(:(let; local x; x = y; x end)) === y
    @test env[:x] === x
    @test_throws "uninitialized local" read_scope(:(let; local x; x = x; x end))
    # An integer becomes the same real number, and a real no integer.
    @test read_scope(:(let; local t::$(Float64); t = y; t end)).element === Float64
    @test_throws "local conversion" read_scope(:(let; local t::$(Int); t = x; t end))
    # A type belongs to the name in the whole scope, so it is given once.
    @test read_scope(:(let; t::Float64 = x; t = y; t end)).element === Float64
    @test_throws "repeated declaration of t" read_scope(:(let; t::Float64 = x; t::Int = y; t end))
    check = RK._AuthoredCallCheck{Tuple{Float64,Int},(:left,:right)}(())
    checked(f) = Expr(:let, Expr(:block), Expr(:block,
        Expr(:call, GlobalRef(RK, :_input_check), QuoteNode(f), :x, :y), :x))
    @test read_scope(checked(check)) === x
    @test_throws "non-authored check" read_scope(checked(identity))
    env[:y] = x
    @test_throws "authored argument right" read_scope(checked(check))
end

@testset "Inlined calls keep their local names and argument checks" begin
    src = RK.flatppl_source(twice, (m=0.25, center=0.75))
    @test RK.prepare(twice)(0.25, 0.75) ≈ (tanh(0.25) - 0.75)^2 + 0.25
    @test evaluate(src, (m=0.25, center=0.75)) ≈ (tanh(0.25) - 0.75)^2 + 0.25
    for n in (1, 23)
        xs = sin.(1:n)
        centers = cos.(1:n)
        program = RK.flatppl_source(distances, (; xs, centers))
        @test RK.prepare(distances)(xs, centers) ≈ sum(abs2, xs .- centers)
        @test evaluate(program, (; xs, centers)) ≈ sum(abs2, xs .- centers)
        @test_throws "authored argument x" RK.flatppl_source(distances, (xs=ones(Int,n), centers=centers))
    end
    data = (x=0.25, m=0.25, s=0.75)
    guarded = RK.flatppl_source(score, data)
    @test count("ifelse(", guarded.text) == 3
    @test occursin("log(port3)", guarded.text)
    @test RK.flatppl_source(score, (x=1.0, m=0.2, s=2.0)).text == guarded.text
    @test RK.prepare(score)(values(data)...) ≈ -0.5 * log(2π) - log(0.75)
    @test evaluate(guarded, data) ≈ -0.5 * log(2π) - log(0.75)
    @test RK.prepare(deferred)(-1.0, -1.0) == 0.0
    src = RK.flatppl_source(deferred, (x=-1.0, y=-1.0))
    @test occursin("log(ifelse(", src.text)
    @test evaluate(src, (x=-1.0, y=-1.0)) == 0.0
    @test src.text == RK.flatppl_source(deferred, (x=2.0, y=-1.0)).text
end

@kernel pair_rows(A, ga, B, gb) = begin
    rows = plate(ga, gb) do i, j
        A[i, :] .* B[j, :]
    end
end

@testset "Elementwise row products use independent indices" begin
    for (m, n, k, len) in ((1,4,1,7), (3,5,4,23))
        A = reshape(sin.(1:m*k), m, k)
        B = reshape(cos.(1:n*k), n, k)
        ga = mod1.(1:len, m)
        gb = mod1.(3 .- (1:len), n - 1)
        data = (; A, ga, B, gb)
        src = RK.flatppl_source(pair_rows, data)
        @test src.text == "kernel(port1, port2, port3, port4) = (port1[port2, :] .* port3[port4, :])"
        @test src.dims == (len, k)
        @test RK.prepare(pair_rows)(A, ga, B, gb) == [A[i,:] .* B[j,:] for (i,j) in zip(ga,gb)]
        @test evaluate(src, data) == A[ga, :] .* B[gb, :]
        @test_throws "row index outside" RK.flatppl_source(pair_rows, (; data..., gb=fill(n+1,len)))
        @test_throws "row index outside" RK.flatppl_source(pair_rows, (; data..., ga=zeros(Int,len)))
        @test_throws "unequal selected row axes" RK.flatppl_source(pair_rows, (; data..., B=ones(n,k+1)))
    end
end

@kernel assembled(A, ga, B, gb, width, nrows, j) = begin
    rows = plate(ga, gb) do i, l
        A[i, :] .* B[l, :]
    end
    M = RK._stack_rows(rows, width, nrows)
    col = view(M, :, j)
    copied = M[:, j]
end
@kernel restack(A, ga, width, nrows) = M = RK._stack_rows(A[ga, :], width, nrows)

@testset "A matrix assembled from plate rows retains both declared axes" begin
    for (m, n, width, nrows, j) in ((1, 4, 1, 7, 1), (3, 5, 4, 23, 3))
        A = reshape(sin.(1:m*width), m, width)
        B = reshape(cos.(1:n*width), n, width)
        ga = mod1.(1:nrows, m)
        gb = mod1.(3 .- (1:nrows), n - 1)
        data = (; A, ga, B, gb, width, nrows, j)
        matrix = RK.flatppl_source(assembled, data; want=:M)
        @test matrix.dims == (nrows, width)
        @test evaluate(matrix, data) == A[ga, :] .* B[gb, :]
        @test endswith(matrix.text, "= (port1[port2, :] .* port3[port4, :])")
        src = RK.flatppl_source(assembled, data; want=:col)
        @test src.dims == (nrows,)
        @test endswith(src.text, "[:, port7]")
        @test RK.prepare(assembled; want=:col)(values(data)...) == A[ga,j] .* B[gb,j]
        @test evaluate(src, data) == A[ga,j] .* B[gb,j]
        copied = RK.flatppl_source(assembled, data; want=:copied)
        @test copied.text == src.text
        @test copied.dims == (nrows,)
        @test RK.prepare(assembled; want=:copied)(values(data)...) == A[ga,j] .* B[gb,j]
        @test evaluate(copied, data) == A[ga,j] .* B[gb,j]
        @test_throws "column index outside" RK.flatppl_source(
            assembled, (; data..., j=width+1); want=:copied)
        emit(d) = RK.flatppl_source(assembled, d; want=:col)
        @test_throws "row width" emit((; data..., width=width+1))
        @test_throws "row count" emit((; data..., nrows=nrows+1))
        @test_throws "row count" emit((; data..., nrows=Float64(nrows)))
        @test_throws "column index outside" emit((; data..., j=width+1))
        # Indexing by a vector already returns a matrix in Julia.
        @test_throws "expected a plate of rows" RK.flatppl_source(restack, (; A, ga, width, nrows))
    end
end

end

module FlatPPLCellTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, @traceable, plate

# These two methods model an application's contiguous block convention.
ranges(offsets) = [(offsets[i]+1):offsets[i+1] for i in 1:length(offsets)-1]
block(x, dims::Tuple{Int}) = x
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(ranges), args) =
    ReactiveKernelsFlatPPL._FlatPPL.block_ranges(ctx, only(args))
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(block), args) =
    ReactiveKernelsFlatPPL._FlatPPL.cell_vector(args...)

@kernel cells(z, offsets, dims, pick, g, t, y, s) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    means = plate(collect(eachindex(t)), views) do i, u
        u[vec(g)[i]] .+ vec(t)[i]
    end
    sums = plate(means, y, s) do m, w, scale
        residuals = plate(m, w, scale) do a, b, c
            ((a - b) / c)^2
        end
        sum(residuals)
    end
    total = sum(sums)
end

@kernel scalar_shape(z, offsets, dims, pick, g) = begin
    blocks = ranges(offsets)
    views = plate(pick, dims) do j, shape
        block(view(z, blocks[j]), shape[j])
    end
    means = plate(views, g) do u, idx
        u[idx]
    end
end

@kernel widths(z, offsets, pick) = begin
    blocks = ranges(offsets)
    y = plate(pick) do j
        length(view(z, blocks[j]))
    end
end

@testset "Selected block widths use both offsets, even for an empty block" begin
    d = (z=ones(5), offsets=[0,2,2,5], pick=[3,2,1,3])
    src = RK.flatppl_source(widths, d; want=:y)
    @test endswith(src.text, "(port2[port3 .+ 1] .- port2[port3])")
    @test src.dims == (4,)
    @test RK.prepare(widths; want=:y)(values(d)...) == [3,0,2,3]
    @test evaluate(src, d) == [3,0,2,3]
    @test RK.flatppl_source(widths, (; d..., pick=[1]); want=:y).text == src.text
end

@testset "Local indices and ragged inner plates" begin
    packed = RK.flatppl_segments([[1, 2, 1], [1]])
    @test packed == (values=[1, 2, 1, 1], starts=[1, 0, 0, 1], ends=[3, 4], cells=[1, 1, 1, 2])
    @test_throws "empty outer column" RK.flatppl_segments(Vector{Int}[])
    @test RK.flatppl_segments([Int[], [4, 0], Int[]]) ==
          (values=[0, 4, 0, 0], starts=[2, 1, 0, 2], ends=[1, 3, 4], cells=[1, 2, 2, 3])

    data = (; z=collect(1.0:5.0), offsets=[0, 2, 5], dims=[(2,), (3,)],
            pick=[2, 1], g=[[3, 1, 3], [2]], t=[[0.5, 0.1, 0.2], [0.3]],
            y=[[1.0, 2.0, 3.0], [1.0]], s=[1.0, 2.0])
    emit(d) = RK.flatppl_source(cells, d; want=:total)
    mu = RK.flatppl_source(cells, data; want=:means)
    @test mu.dims == (4,)
    @test endswith(mu.text, "(port1[port2[port4[port5.cells]] .+ port5.values] .+ port6.values)")
    src = emit(data)
    @test src.dims == ()
    @test count("scan(", src.text) == 1
    @test occursin("port8[port5.cells]", src.text)
    @test isempty(src.constants)
    expected = (5.5-1.0)^2 + (3.1-2.0)^2 + (5.2-3.0)^2 + ((2.3-1.0)/2.0)^2
    @test RK.prepare(RK.plan(cells; want=:total))(values(data)...) ≈ expected
    parts = map(RK.flatppl_segments, (; data.g, data.t, data.y))
    @test evaluate(src, (; data..., parts...)) ≈ expected

    for n in (1, 17)
        g = [fill(1, i) for i in 1:n]
        repeated = (; data..., g, pick=ones(Int, n), s=ones(n),
                    t=[zeros(i) for i in 1:n], y=[ones(i) for i in 1:n])
        @test emit(repeated).text == src.text
        other = RK.flatppl_source(cells, repeated; want=:means)
        @test other.text == mu.text
        @test other.dims == (sum(1:n),)
    end

    # The third local element of the first block would spill into the
    # next block even though the corresponding packed index is valid.
    for j in (0, -1, 3)
        @test_throws "outside local block" emit((; data..., g=[[3, 1, 3], [j]]))
    end
    @test_throws "empty index cell" emit((; data..., g=[[3, 1, 3], Int[]]))
    @test_throws "invalid block offsets" emit((; data..., offsets=[1, 2, 5]))
    @test_throws "invalid block offsets" emit((; data..., offsets=[0, 6, 5]))
    @test_throws "invalid block offsets" emit((; data..., offsets=[0, typemax(Int), typemax(Int)]))
    @test_throws "packed block length" emit((; data..., offsets=[0, 2, 4]))
    @test_throws "outside block table" emit((; data..., pick=[3, 1]))
    @test_throws "block shape mismatch" emit((; data..., dims=[(3,), (2,)]))
    @test_throws "unaligned ragged inputs" emit((; data..., t=[ones(2), ones(2)]))
    @test_throws "unaligned ragged inputs" emit((; data..., y=[ones(2), ones(2)]))
    @test_throws "unequal vector lengths" emit((; data..., s=[1.0]))

    # A position in the shape column gives a tuple. The same position
    # inside that tuple gives an Int and cannot select the block method.
    one = (; z=[1., 2.], offsets=[0, 2], dims=[(2,)], pick=[1], g=[[1, 1]])
    @test_throws "scalar field of a cell shape" RK.flatppl_source(scalar_shape, one; want=:means)
end

import SpecialFunctions, LogExpFunctions, LinearAlgebra

@kernel passed(z::Vector{Float64}, sigma::Real, t::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    means = plate(z, t) do a, ti
        exp(a) .* ti
    end
    sums = plate(means, y) do m, yi
        terms = plate(yi, m, sigma) do a, b, s
            -0.5 * abs2((a - b) / s) - log(s)
        end
        sum(terms)
    end
    total = sum(sums)
end
@kernel captured(z::Vector{Float64}, sigma::Real, t::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    means = plate(z, t) do a, ti
        exp(a) .* ti
    end
    sums = plate(means, y) do m, yi
        terms = plate(yi, m) do a, b
            -0.5 * abs2((a - b) / sigma) - log(sigma)
        end
        sum(terms)
    end
    total = sum(sums)
end

@testset "The rows of a cell read a scalar that all cells share" begin
    z = [0.1, -0.2, 0.3]
    t = [[0.1, 0.5, 0.9], [0.4], [0.2, 0.6]]
    y = [[1.0, 0.8, 0.2], [2.0], [0.7, 0.4]]
    gap(x) = [x[1], Float64[], x[3]]
    for k in (passed, captured), sigma in (0.7, 2), (t, y) in ((t, y), (gap(t), gap(y)))
        d = (; z, sigma, t, y)
        src = RK.flatppl_source(k, d; want=:total)
        packed = map(RK.flatppl_segments, (; t, y))
        @test evaluate(src, (; d..., packed...)) ≈ RK.prepare(k; want=:total)(values(d)...)
    end
end

@traceable count_term(eta, n) = eta * n - exp(eta)
@traceable trial_term(eta, n, k) = n >= k >= 0 ? k * eta - n * log1p(exp(eta)) : throw(ArgumentError("trials"))
@kernel count_cells(z::Vector{Float64}, t::Vector{Vector{Float64}}, y::Vector{Vector{Int}}) = begin
    means = plate(z, t) do a, ti
        a .+ ti
    end
    sums = plate(means, y) do m, yi
        terms = plate(yi, m) do n, eta
            count_term(eta, n)
        end
        sum(terms)
    end
    total = sum(sums)
end
@kernel trial_cells(z::Vector{Float64}, t::Vector{Vector{Float64}}, y::Vector{Vector{Int}},
                    n::Vector{Vector{Int}}, extra::Vector{Int}) = begin
    means = plate(z, t) do a, ti
        a .+ ti
    end
    sums = plate(means, y, n, extra) do m, yi, ni, e
        terms = plate(yi, ni, m, e) do k, j, eta, more
            trial_term(eta, j + more, k)
        end
        sum(terms)
    end
    total = sum(sums)
end
# No vector of these cells is computed.
@kernel rate_cells(z::Vector{Float64}, y::Vector{Vector{Int}}) = begin
    sums = plate(z, y) do a, yi
        terms = plate(yi, a) do n, eta
            count_term(eta, n)
        end
        sum(terms)
    end
    total = sum(sums)
end
@kernel one_rate(a::Float64, y::Vector{Vector{Int}}) = begin
    sums = plate(y) do yi
        terms = plate(yi) do n
            count_term(a, n)
        end
        sum(terms)
    end
    total = sum(sums)
end
@kernel dotted_counts(z::Vector{Float64}, t::Vector{Vector{Float64}}, y::Vector{Vector{Int}}) = begin
    sums = plate(z, t, y) do a, ti, yi
        sum((a .+ ti) .* yi .- exp.(a .+ ti))
    end
    total = sum(sums)
end
@kernel cell_counts(y::Vector{Vector{Int}}) = begin
    total = plate(y) do yi
        length(yi)
    end
end
@kernel joined_counts(a::Float64, y::Vector{Vector{Int}}) = begin
    total = plate(y) do yi
        vcat(a, yi)
    end
end
@kernel cell_reads(z::Vector{Float64}, g::Vector{Vector{Int}}) = begin
    total = plate(g) do gi
        sum(z[gi])
    end
end

@testset "The rows of a cell read integers such as counts" begin
    text(k, d) = RK.flatppl_source(k, d; want=:total)
    pack(x) = x isa Vector{<:Vector} ? RK.flatppl_segments(x) : x
    function check(k, d)
        src = text(k, d)
        @test evaluate(src, map(pack, d)) ≈ RK.prepare(k; want=:total)(values(d)...)
        src
    end
    d = (z=[0.2, -0.3], t=[[0.1, 0.5, 0.9], [0.4]], y=[[1, 0, 2], [3]])
    @test evaluate(text(count_cells, d), map(pack, d)) ≈ -4.672948457068561
    # Empty cells at the start, in the middle and at the end.
    gaps(x::Vector{Vector{T}}) where {T} = [T[], x[1], T[], x[2], T[]]
    e = (z=[0.7, 0.2, 0.1, -0.3, 0.6], t=gaps(d.t), y=gaps(d.y))
    wide = (z=sin.(1:40), t=[cos.(1:i) for i in 1:40], y=[collect(1:i) for i in 1:40])
    for k in (count_cells, dotted_counts)
        @test check(k, d).text == check(k, e).text == check(k, wide).text
    end
    # A column of integers beside one integer per cell. The bound integers
    # settle the check, for which a padding entry counts as the last real one.
    n, extra = [[2, 1, 2], [3]], [1, 0]
    trials = check(trial_cells, (; d..., n, extra))
    @test check(trial_cells, (; e..., n=gaps(n), extra=[-9, 1, -9, 0, -9])).text == trials.text
    @test_throws "trials" text(trial_cells, (; d..., n, extra=[1, -1]))
    # A cell can read only its data and scalars.
    @test check(rate_cells, (; d.z, d.y)).text == check(rate_cells, (; e.z, e.y)).text
    @test check(one_rate, (; a=0.3, d.y)).text == check(one_rate, (; a=0.3, e.y)).text
    lengths = text(cell_counts, (; e.y))
    @test evaluate(lengths, (; y=pack(e.y))) == length.(e.y)
    @test lengths.text == text(cell_counts, (; d.y)).text
    # Vectors of a cell need equal lengths, and a gather needs an entry.
    @test_throws "different cell layouts" text(count_cells, (; d..., y=[[1, 0], [2, 3]]))
    @test_throws "column of empty cells" text(count_cells, (; d..., t=[Float64[], Float64[]], y=[Int[], Int[]]))
    @test_throws "requires real scalars or vectors" text(joined_counts, (; a=0.5, d.y))
    @test_throws "empty index cell" text(cell_reads, (; d.z, g=[[1], Int[]]))
end

end

module FlatPPLPredictorTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, @traceable, plate

@kernel checked(x::Float64, b::Float64, labels::AbstractVector{String}) = y = x
@kernel derived(a, b, labels) = begin
    loc = exp.(a)
    y = checked(loc, b, labels)
end
@kernel vector_arg(x::AbstractVector{Float64}) = y = x
@kernel vector_result(a) = begin
    loc = exp.(a)
    y = vector_arg(loc)
end
@kernel join_reals(a, b) = y = vcat(a, b)
@kernel design(M, a, b) = begin
    coef = vcat(a, b)
    y = M * coef
end

@testset "Authored type checks on intermediate results" begin
    args = (; a=0.25, b=2.0, labels=["first"])
    p = RK.plan(derived; want=:y)
    @test RK.prepare(p)(args.a, args.b, args.labels) == exp(args.a)
    @test evaluate(RK.flatppl_source(p, args), args) == exp(args.a)
    @test RK.flatppl_source(p, args).inputs == [:a]
    @test_throws "requires Float64" RK.flatppl_source(p, (; args..., a=[0.25]))
    @test_throws "requires Float64" RK.flatppl_source(p, (; args..., b=2))
    @test_throws "requires AbstractVector" RK.flatppl_source(p, (; args..., labels=[1]))
    q = RK.plan(vector_result; want=:y)
    @test RK.flatppl_source(q, (a=[0.2,0.3],)).dims == (2,)
    @test_throws "requires AbstractVector" RK.flatppl_source(q, (a=0.2,))
    # A user check on a computed vector cannot be proved from its type.
    check = RK.InputCheck(only(q.have).id, x -> error("requires the actual data"), (only(q.want),))
    push!(q.checks, check)
    @test_throws "check on intermediate" RK.flatppl_source(q, (a=[0.2,0.3],))
    # Nor one that reads its entries: it is refused, not left out.
    q.checks[end] = RK.InputCheck(only(q.have).id, x -> (x[1] < 5 || error("too large"); nothing), (only(q.want),))
    @test_throws "check on intermediate" RK.flatppl_source(q, (a=[0.2,0.3],))
end

@testset "Concatenation preserves the coefficient order" begin
    for (a,b,pattern) in ((0.4,[1.,2.],"cat([port1], port2)"),
                          ([1.,2.],0.4,"cat(port1, [port2])"),
                          (0.4,1.2,"cat([port1], [port2])"),
                          ([0.4],[1.2],"cat(port1, port2)"))
        result = RK.flatppl_source(join_reals, (; a,b); want=:y)
        @test endswith(result.text, pattern)
        @test result.dims == size(vcat(a, b))
    end
    @test_throws "real scalars or vectors" RK.flatppl_source(join_reals, (; a=1,b=[0.3]); want=:y)
    small = RK.flatppl_source(design, (; M=ones(3,3), a=0.5, b=[0.1,0.3]); want=:y)
    large = RK.flatppl_source(design, (; M=ones(17,9), a=0.5, b=ones(8)); want=:y)
    @test small.text == large.text
    @test large.dims == (17,)
    @test occursin("port1 * cat([port2], port3)", small.text)
end

@traceable level(mu, sigma) = mu + sigma^2 / 2
ordinary(mu, sigma) = mu + sigma^2 / 2
cube(x) = x^3
other(x, n) = x+n
shift(x) = Base.literal_pow(other, x, Val(2))
@kernel traced(mu, sigma) = y = level(mu, sigma)
@kernel plain(mu, sigma) = y = ordinary(mu, sigma)
@kernel cubed(a) = y = cube(a)
@kernel shifted(a) = y = shift(a)
@kernel eager(flag, x, y) = z = ifelse(flag, x, y)
@kernel deferred(flag, x, y) = z = flag ? log(x) : y

@testset "Lowered real squares and bound flags" begin
    for spec in (traced, plain)
        f = RK.flatppl_source(spec, (; mu=0.75, sigma=-0.25); want=:y)
        @test occursin("arg2 * arg2", f.text)
        @test isempty(f.constants)
        @test RK.prepare(spec; want=:y)(0.75,-0.25) == 0.78125
        @test evaluate(f, (mu=0.75, sigma=-0.25)) == 0.78125
    end
    @test_throws ArgumentError RK.flatppl_source(shifted, (a=0.25,); want=:y)
    @test_throws ArgumentError RK.flatppl_source(cubed, (a=0.25,); want=:y)
    @test_throws "non-real square" RK.flatppl_source(traced, (; mu=0.25, sigma=2); want=:y)
    args = (; flag=true, x=-1.0, y=0.4)
    f = RK.flatppl_source(eager, args; want=:z)
    @test f.text == RK.flatppl_source(eager, (; args..., flag=false); want=:z).text
    @test endswith(f.text, "ifelse(port1, port2, port3)")
    @test evaluate(f, args) == -1.0
    guarded = RK.flatppl_source(deferred, (; args..., flag=false); want=:z)
    @test endswith(guarded.text, "ifelse(port1, log(ifelse(port1, port2, 1.0)), port3)")
    @test evaluate(guarded, (; args..., flag=false)) == 0.4
end

ranges(offsets) = [(offsets[i]+1):offsets[i+1] for i=1:length(offsets)-1]
block(x, dims::Tuple{Int}) = x
block(x, dims::Tuple{}) = x[1]
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(ranges), args) =
    ReactiveKernelsFlatPPL._FlatPPL.block_ranges(ctx, only(args))
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(block), args) =
    ReactiveKernelsFlatPPL._FlatPPL.cell_block(args...)

@kernel scales(s, offsets, dims, pick, t) = begin
    blocks = ranges(offsets)
    sig = plate(collect(eachindex(t)), pick) do i, j
        block(view(s, blocks[j]), dims[j])
    end
    y = plate(collect(eachindex(t)), sig) do i, x
        x
    end
end
@kernel product(a, b, oa, ob, da, db, ia, ib, g, t) = begin
    la = ranges(oa)
    lb = ranges(ob)
    loc = plate(collect(eachindex(t)), ia) do i, j
        block(view(a, la[j]), da[j])
    end
    ls = plate(collect(eachindex(t)), ib) do i, j
        block(view(b, lb[j]), db[j])
    end
    z = plate(collect(eachindex(t)), loc, ls) do i, x, u
        x .* exp.(u)
    end
    y = plate(collect(eachindex(t)), z) do i, v
        v[vec(g)[i]] .+ vec(t)[i]
    end
end
@kernel selected(a, b, oa, ob, da, db, ia, ib, g, t, rows) = begin
    computed = product(a, b, oa, ob, da, db, ia, ib, g, t)
    y = computed[rows]
end

@testset "Scalar cells and independently selected transformed blocks" begin
    t = [[0.1,0.5,0.9], [0.4,1.1]]
    s = (; s=[0.5,2.0], offsets=[0,1,2], dims=[(),()], pick=[1,2], t)
    scale(d) = RK.flatppl_source(scales, d; want=:y)
    f = scale(s)
    @test f.dims == (2,)
    @test endswith(f.text, "port1[port2[port4] .+ 1]")
    @test scale((; s..., pick=[2,2])).text == f.text
    @test RK.prepare(scales; want=:y)(s.s, s.offsets, s.dims, [2,2], t) == [2.0,2.0]
    @test evaluate(f, (; s..., pick=[2,2])) == [2.0, 2.0]
    @test_throws "scalar block length" scale((; s..., offsets=[0,2,2]))
    @test_throws "scalar block length" scale((; s..., offsets=[0,0,2]))
    @test_throws "outside block table" scale((; s..., dims=[()]))
    m = (; a=sin.(1:6), b=cos.(1:6), oa=[0,2,6], ob=[0,4,6], da=[(2,),(4,)],
         db=[(4,),(2,)], ia=[2,1], ib=[1,2], g=[[3,1,3],[2,1]], t)
    emit(d) = RK.flatppl_source(product, d; want=:y)
    pred = emit(m)
    @test pred.dims == (5,)
    @test occursin("port1[port3[port7[port9.cells]] .+ port9.values]", pred.text)
    @test occursin("exp.(port2[port4[port8[port9.cells]] .+ port9.values])", pred.text)
    expected = [m.a[2 .+ m.g[1]] .* exp.(m.b[m.g[1]]) .+ t[1],
                m.a[m.g[2]] .* exp.(m.b[4 .+ m.g[2]]) .+ t[2]]
    @test RK.prepare(product; want=:y)(values(m)...) == expected
    inputs = (; m..., g=RK.flatppl_segments(m.g), t=RK.flatppl_segments(t))
    @test evaluate(pred, inputs) == reduce(vcat, expected)
    @test_throws "unequal local block widths" emit((; m..., ib=[2,1]))
    @test_throws "outside local block" emit((; m..., g=[m.g[1],[1,3]]))
    select(rows) = RK.flatppl_source(selected, (; m..., rows); want=:y)
    @test select([1,2]).dims == pred.dims
    @test select([2,1]).dims == pred.dims
    @test select([2,1]).text == select([1,2]).text
    @test_throws "take each of them once" select([1,1])
    @test_throws "take each of them once" select([1])
    for k in (3,17)
        @test scale((; s..., pick=fill(2,k), t=fill(t[1],k))).text == f.text
        other = (; m..., ia=fill(2,k), ib=fill(1,k),
                 g=fill(fill(3,k),k), t=fill(zeros(k),k))
        @test emit(other).text == pred.text
        @test emit(other).dims == (k*k,)
    end
end

end

module FlatPPLDimensionTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel

@kernel scaled(a, b, M) = y = a * (b * sqrt(2pi)) ^ (size(M, 2) / 2)
@kernel greek(a, b, M) = y = a * (b * sqrt(2π)) ^ (size(M, 2) / 2)
@kernel extent(M, d) = y = size(M, d)
@kernel trailing(M) = y = size(M, 2) + 10 * size(M, 3)
@kernel power(x, y) = z = x^y
@kernel first_value(a, b) = y = ifelse(true, a, b)
@kernel second_value(a, b) = y = ifelse(false, a, b)
@kernel quotient(a, b) = y = a / b
@kernel local_factor(a, pi) = y = a * sqrt(2pi)

function generated_gather()
    helper = RK.compile_helper(:(transform(x, idx) = begin
        nx = $Base.size(x, 1)
        n = $Base.size(idx, 1)
        exp.(x[idx])
    end); mod=@__MODULE__)
    @kernel selected(x, idx) = y = helper(x, idx)
end

function with_module(owner)
    helper = RK.compile_helper(:(shift(x, size) = $owner.size(x, 1) + size);
                               mod=@__MODULE__)
    @kernel shifted(x, offset) = y = helper(x, offset)
end

@testset "Qualified calls in generated helpers" begin
    # The helper's argument named size must not shadow the embedded module.
    for owner in (Base, QuoteNode(Base), :Base)
        k = with_module(owner)
        f = RK.prepare(k; want=:y)
        for x in ([4], [2, 1, 2], [1.0, 3.0], ones(5, 2))
            @test f(x, 0.25) == size(x, 1) + 0.25
            src = RK.flatppl_source(k, (; x, offset=0.25); want=:y)
            @test evaluate(src, (; x, offset=0.25)) == size(x, 1) + 0.25
            @test src.text == "kernel(port1, port2) = (sizeof(port1)[1] + port2)"
        end
    end

    # A generated preamble can read both the label count and index count
    # even if neither name occurs in the final expression.
    k = generated_gather()
    f = RK.prepare(k; want=:y)
    for (x, idx) in (([0.2, -0.5], [2, 1, 2]), (collect(0.1:0.1:0.3), repeat(1:3, 12)))
        @test f(x, idx) == exp.(x[idx])
        src = RK.flatppl_source(k, (; x, idx); want=:y)
        @test src.dims == (length(idx),)
        @test evaluate(src, (; x, idx)) == exp.(x[idx])
        @test src.text == "kernel(port1, port2) = exp.(port1[port2])"
    end
    @test_throws "index outside" RK.flatppl_source(k, (; x=[0.1], idx=[2]); want=:y)
end

@testset "Vector dimensions read the bound axis" begin
    for M in ([0.1], [1, 2, 3])
        @test RK.flatppl_source(extent, (; M, d=1); want=:y).text ==
              "kernel(port1, port2) = sizeof(port1)[port2]"
        # FlatPPL vectors have just one stored axis. Indexing the shape
        # at another position cannot implement Julia's trailing singleton.
        for d in (0, 2, 1.0, [1])
            @test_throws "vector dimension" RK.flatppl_source(extent, (; M, d); want=:y)
        end
        # The source can name such an axis: its length is one for every binding.
        @test RK.flatppl_source(trailing, (; M); want=:y).text == "kernel(port1) = (1 + (10 * 1))"
        @test RK.prepare(trailing; want=:y)(M) == 11
        @test evaluate(RK.flatppl_source(trailing, (; M); want=:y), (; M)) == 11
    end
    @test RK.flatppl_source(trailing, (; M=ones(2, 4)); want=:y).text == "kernel(port1) = (sizeof(port1)[2] + (10 * 1))"
end

@testset "Matrix axes remain in the exponent" begin
    args = (; a=0.3, b=0.6, M=ones(4,1))
    source(k, data=args) = RK.flatppl_source(k, data; want=:y, name=:amp)
    s = source(scaled)
    @test s.inputs == [:a, :b, :M]
    @test s.text == source(greek).text
    @test s.constants == source(greek).constants == ["amp_c1" => 2π]
    @test endswith(s.text, "(port1 * ((port2 * sqrt(bound.amp_c1)) ^ (sizeof(port3)[2] / 2)))")
    f = RK.prepare(scaled; want=:y)
    for (m, n) in ((4,1), (3,2), (4,3), (5,5))
        M = ones(m,n)
        @test source(scaled, (; args..., M)).text == s.text
        @test f(args.a, args.b, M) == args.a * (args.b * sqrt(2π)) ^ (n / 2)
        @test evaluate(s, (; args..., M)) == args.a * (args.b * sqrt(2π)) ^ (n / 2)
        for d in (1, 2)
            result = source(extent, (; M, d))
            @test endswith(result.text, "sizeof(port1)[port2]")
            @test result.dims == ()
            @test evaluate(result, (; M, d)) == size(M, d)
        end
    end
    for d in (0, -1, 3, 1.0, [1])
        @test_throws "matrix dimension" source(extent, (; M=args.M, d))
    end
    @test_throws "empty input" source(scaled, (; args..., M=zeros(0,1)))
    @test_throws ArgumentError source(quotient, (; a=1, b=0))
    @test endswith(source(quotient, (; a=1, b=2.5)).text, "(port1 / port2)")
    # A local pi is an ordinary real input to the product with the integer 2.
    local_pi = source(local_factor, (; a=0.3, pi=3.0))
    @test local_pi.inputs == [:a, :pi]
    @test isempty(local_pi.constants)
    @test endswith(local_pi.text, "(port1 * sqrt((2 * port2)))")
    @test RK.prepare(local_factor; want=:y)(0.3, 3.0) == 0.3 * sqrt(6.0)
    @test evaluate(local_pi, (a=0.3, pi=3.0)) == 0.3 * sqrt(6.0)
    @test endswith(RK.flatppl_source(power, (; x=1.2, y=0.5); want=:z).text,
                   "(port1 ^ port2)")
end

@testset "Boolean literals keep the authored selection" begin
    for (spec, flag) in ((first_value,true), (second_value,false))
        val = RK.flatppl_source(spec, (; a=0.1, b=0.8); want=:y)
        @test isempty(val.constants)
        @test endswith(val.text, "ifelse($flag, port1, port2)")
        @test RK.prepare(spec; want=:y)(0.1,0.8) == (flag ? 0.1 : 0.8)
        @test evaluate(val, (a=0.1, b=0.8)) == (flag ? 0.1 : 0.8)
    end
end

end

module FlatPPLBroadcastSquareTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel squares(x) = y = x .^ 2
@kernel scale(se, sigma) = y = sqrt.(se .^ 2 .+ sigma .^ 2)
@kernel by_cell(x) = begin
    y = plate(x) do a
        a .^ 2
    end
end
@kernel cubes(x) = y = x .^ 3
@kernel undotted(x) = y = x^2
@kernel as_float(x) = y = float(x)
@kernel as_floats(x) = y = float.(x)
@kernel guarded(x) = y = x >= 0 ? exp(-float(x)) : exp(float(x))
other(a, b) = a + b
@kernel different(x) = y = RK._native_broadcasted(Base.literal_pow, other, x, Base.Val(2))

emit(k, data) = RK.flatppl_source(k, data; want=:y, name=:predict)

@testset "Literal squares preserve the broadcast axis" begin
    x = [-0.5, 0.0, 0.75]
    s = emit(squares, (; x))
    @test s.text == emit(by_cell, (; x)).text
    @test endswith(s.text, "(port1 .* port1)")
    @test endswith(emit(squares, (; x=-0.5)).text, "(port1 * port1)")
    @test RK.prepare(squares; want=:y)(x) == x .* x
    @test evaluate(s, (; x)) == x .* x
    data = (; se=x, sigma=[0.0, -0.5, 0.25])
    f = emit(scale, data)
    @test f.inputs == [:se, :sigma]
    @test isempty(f.constants)
    @test endswith(f.text, "sqrt.(((port1 .* port1) .+ (port2 .* port2)))")
    @test endswith(emit(scale, (; se=x, sigma=0.3)).text,
                   "sqrt.(((port1 .* port1) .+ (port2 * port2)))")
    native = RK.prepare(scale; want=:y)
    for n in (1, 2, 37, 5001)
        se, sigma = sin.(1:n), cos.(1:n)
        current = emit(scale, (; se, sigma))
        @test current.text == f.text
        @test current.dims == (n,)
        @test native(se, sigma) == sqrt.(se .^ 2 .+ sigma .^ 2)
        @test evaluate(current, (; se, sigma)) == sqrt.(se .^ 2 .+ sigma .^ 2)
    end
    # The multiplication is valid only for a real square with Base.^.
    @test_throws ArgumentError emit(different, (; x))
    @test_throws ArgumentError emit(cubes, (; x))
    @test_throws "non-real square" emit(undotted, (; x))
    @test_throws "non-real square" emit(squares, (; x=[1, 2]))
    @test_throws "empty input" emit(squares, (; x=Float64[]))
    @test_throws "unequal vector lengths" emit(scale, (; se=x, sigma=ones(2)))
end

@testset "Float64 already has the requested floating type" begin
    for (spec, x) in ((as_float, -0.0), (as_floats, [-1.0, 0.0, 1.0]))
        f = emit(spec, (; x))
        @test f.text == "predict(port1) = port1"
        @test f.dims == size(x)
        @test isequal(RK.prepare(spec; want=:y)(x), x)
        @test isequal(evaluate(f, (; x)), x)
    end
    # An integer converts to a real. Deferred calls must stay guarded.
    @test emit(as_float, (; x=1)).text == "predict(port1) = (1.0 * port1)"
    @test RK.prepare(as_float; want=:y)(1) === 1.0
    @test evaluate(emit(as_float, (; x=1)), (; x=1)) === 1.0
    tails = emit(guarded, (; x=-1000.0))
    @test count("exp(ifelse(", tails.text) == 2
    @test tails.text == emit(guarded, (; x=1000.0)).text
end

end

module FlatPPLRowSumTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel sums(A) = y = sum(A; dims=2)
@kernel rows(A) = y = vec(sum(A; dims=2))
@kernel scaled(A, rho) = y = rho^2 .* vec(sum(A, dims=2))
@kernel cols(A) = y = sum(A; dims=1)
@kernel other_axis(A,d) = y = sum(A; dims=d)
@kernel with_init(A) = y = sum(A; dims=2, init=1.0)
@kernel several(a,b,c,d) = y = a + b + c + d
@kernel together(a,b,c,d) = y = a .+ b .+ c .+ d
@kernel add_cells(a,b,c) = begin
    y = plate(a,b,c) do x,u,v
        x + u + v
    end
end
@kernel picked(z, groups) = begin
    y = plate(groups) do g
        z[g]
    end
end
@kernel counts(groups) = begin
    y = plate(groups) do g
        length(g)
    end
end
@kernel gathered_counts(z, groups) = begin
    y = plate(groups) do g
        length(z[g])
    end
end
@kernel product_counts(groups) = begin
    y = plate(groups) do g
        length(g .* g)
    end
end
@kernel totals(z, groups) = begin
    y = plate(groups) do g
        sum(z[g])
    end
end
@kernel by_order(z, groups, ord) = begin
    y = plate(ord) do i
        z[groups[i]]
    end
end

emit(spec, data) = RK.flatppl_source(spec, data; want=:y, name=:predict)

@testset "A cell length counts entries, including repeats and excluding padding" begin
    groups = [[2,2,1], [1], [1,2]]
    z = [0.0, 0.5]
    for (spec, data, port) in ((counts, (; groups), "port1"),
                               (gathered_counts, (; z, groups), "port2"))
        src = emit(spec, data)
        @test src.dims == (3,)
        widths = "($port.ends .- cat([0], $port.ends)[indicesof($port.ends)])"
        # Integers of a cell can be empty, positions of a gather cannot.
        @test endswith(src.text, spec === counts ?
            "ifelse.($port.starts[$port.ends] .== 2, 0, $widths)" : widths)
        @test RK.prepare(spec; want=:y)(values(data)...) == [3,1,2]
        @test evaluate(src, (; data..., groups=RK.flatppl_segments(groups))) == [3,1,2]
        @test emit(spec, (; data..., groups=fill([1,1], 500))).text == src.text
    end
    @test_throws "outside shared vector" emit(gathered_counts, (; z, groups=[[3]]))
    reals = [Float64[], [0.0], [1.0,2.0], Float64[], Float64[]]
    packed = RK.flatppl_segments(reals)
    @test packed.starts[packed.ends] == [2,1,0,2,2]
    @test ifelse.(packed.starts[packed.ends] .== 2, 0, diff([0; packed.ends])) == length.(reals)
    for spec in (counts, product_counts)
        src = emit(spec, (groups=reals,))
        @test src.dims == (5,)
        @test occursin("ifelse.(port1.starts[port1.ends] .== 2, 0,", src.text)
        @test RK.prepare(spec; want=:y)(reals) == [0,1,2,0,0]
        @test evaluate(src, (groups=packed,)) == [0,1,2,0,0]
        @test emit(spec, (groups=[Float64[]],)).text == src.text
        @test emit(spec, (groups=[ones(501)],)).text == src.text
    end
end

@testset "Matrix row sums retain their axis until vec" begin
    A = [1.0 2.0; -3.0 5.0; 7.0 -3.0]
    m, v = emit(sums, (; A)), emit(rows, (; A))
    @test v.text == "predict(port1) = (port1 * ones(sizeof(port1)[2]))"
    @test occursin("colstack(splitblocks(", m.text)
    @test RK.prepare(sums)(A) == reshape([3.0,2.0,4.0], 3, 1)
    @test RK.prepare(rows)(A) == [3.0,2.0,4.0]
    @test evaluate(m, (; A)) == sum(A; dims=2)
    @test evaluate(v, (; A)) == vec(sum(A; dims=2))
    @test occursin("((port2 * port2) .* (port1 * ones(sizeof(port1)[2])))",
                   emit(scaled, (; A, rho=.3)).text)
    for (n,k) in ((1,1), (4,1), (1,9), (17,5), (7,901))
        data = (A=ones(n,k),)
        @test emit(sums, data).text == m.text
        @test emit(sums, data).dims == (n,1)
        @test emit(rows, data).text == v.text
        @test emit(rows, data).dims == (n,)
    end
    # The sums of the columns are one row.
    c = emit(cols, (; A))
    @test c.dims == size(RK.prepare(cols)(A)) == (1, 2)
    @test evaluate(c, (; A)) == sum(A; dims=1)
    for (n,k) in ((1,1), (4,1), (1,9), (17,5))
        @test emit(cols, (A=ones(n,k),)).text == c.text
        @test emit(cols, (A=ones(n,k),)).dims == (1,k)
    end
    @test_throws ArgumentError emit(other_axis, (; A, d=2))
    @test_throws ArgumentError emit(with_init, (; A))
    @test_throws ArgumentError emit(rows, (A=ones(4),))
    @test_throws ArgumentError emit(rows, (A=zeros(3,0),))
end

@testset "Real addition in argument order" begin
    data = (; a=1e16, b=-1e16, c=1.0, d=2.0)
    @test RK.prepare(several)(values(data)...) == 3.0
    @test evaluate(emit(several, data), data) == 3.0
    @test endswith(emit(several, data).text, "(((port1 + port2) + port3) + port4)")
    for n in (1, 12, 901)
        a,b,c = ones(n), zeros(n), fill(2.0, n)
        x = emit(together, (; a,b,c,d=.75))
        @test endswith(x.text, "(((port1 .+ port2) .+ port3) .+ port4)")
        @test x.dims == (n,)
        @test evaluate(x, (; a,b,c,d=.75)) == fill(3.75, n)
        @test endswith(emit(add_cells, (; a,b,c)).text, "((port1 .+ port2) .+ port3)")
    end
    @test_throws "unequal vector lengths" emit(together, (a=ones(2), b=1., c=ones(3), d=.2))
    # Each addition promotes an integer beside a real, as in Julia.
    @test emit(several, (; data..., c=1)).text == emit(several, data).text
    @test RK.prepare(several)(1e16, -1e16, 1, 2.0) === 3.0
    mixed = (; data..., c=1)
    @test evaluate(emit(several, mixed), mixed) === 3.0
end

@testset "Cells gather from a shared real vector" begin
    z = [0.2,0.5,-0.7,1.3,1.1,-0.2]
    groups = [[2,4],[1],[3,5,6]]
    src = emit(picked, (; z,groups))
    @test src.text == "predict(port1, port2) = port1[port2.values]"
    sums = emit(totals, (; z,groups))
    @test count("scan(", sums.text) == 1
    @test occursin("values = port1[port2.values]", sums.text)
    for g in (groups, [[4,4,2],[6],[6,1,6],[1,1]], [[3]], [fill(2, 300), [4]])
        d = (; z, groups=g)
        @test emit(picked, d).text == src.text
        @test emit(picked, d).dims == (sum(length, g),)
        @test emit(totals, d).text == sums.text
        @test emit(totals, d).dims == (length(g),)
        @test RK.prepare(totals)(z,g) ≈ [sum(z[idx]) for idx in g]
        packed = (; z, groups=RK.flatppl_segments(g))
        @test evaluate(src, packed) == z[reduce(vcat, g)]
        @test evaluate(sums, packed) ≈ [sum(z[idx]) for idx in g]
    end
    for g in ([[1],[0,2]], [[7],[1]], [[1],Int[]])
        @test_throws ArgumentError emit(picked, (; z,groups=g))
    end
    # One text for every order, also for the one that changes nothing.
    ordered = emit(by_order, (; z,groups,ord=[2,1,3]))
    @test ordered.dims == (6,)
    for ord in ([3,1,2], [1,2,3])
        @test emit(by_order, (; z,groups,ord)).text == ordered.text
    end
    @test_throws "take each of them once" emit(by_order, (; z,groups,ord=[2,1,1]))
    @test_throws ArgumentError emit(picked, (; z=1.0, groups))
    @test_throws ArgumentError emit(picked, (; z=[1,2,3,4,5,6], groups))
end

end

module FlatPPLCellBroadcastTests

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

using ..FlatPPLValues: evaluate

@kernel literal(z, x, groups) = begin
    y = plate(z, groups) do u, g
        exp(u) .+ 0.0 .* x[g]
    end
end
@kernel weighted(z, x, groups, w) = begin
    y = plate(z, groups) do u, g
        exp(u) .+ w .* x[g]
    end
end
@kernel totals(z, x, groups, w) = begin
    y = plate(z, groups) do u, g
        sum(exp(u) .+ w .* x[g])
    end
end
@kernel alternate(z, x, groups, w) = begin
    y = plate(z, groups, w) do u, g, v
        x[g] .* v .+ exp(u)
    end
end
@kernel unaligned(x, groups, v) = begin
    y = plate(groups, v) do g, a
        a .+ x[g]
    end
end
@kernel paired(x, groups, other) = begin
    y = plate(groups, other) do g, h
        x[g] .* x[h]
    end
end
@kernel guarded(x, groups, w) = begin
    y = plate(groups) do g
        w > 0.0 ? w .* x[g] : x[g]
    end
end

emit(f, d) = RK.flatppl_source(f, d; want=:y, name=:predict)

@testset "Broadcast scalars to the entries of each gather" begin
    z = [0.1, -0.25, 0.78]
    x = [0.5, 1.5, 1.0, -0.5, -1.5, 2.0]
    groups = [[2,4], [1], [3,5,6]]
    zeroed = emit(literal, (; z,x,groups))
    @test zeroed.dims == (6,)
    @test zeroed.constants == ["predict_c1" => 0.0]
    @test endswith(zeroed.text,
        "(exp.(port1)[port3.cells] .+ (bound.predict_c1 .* port2[port3.values]))")
    d = (; z,x,groups,w=-0.75)
    flat, summed = emit(weighted, d), emit(totals, d)
    @test endswith(flat.text, "(exp.(port1)[port3.cells] .+ (port4 .* port2[port3.values]))")
    @test count("scan(", summed.text) == 1
    @test occursin("values = (exp.(port1)[port3.cells]", summed.text)
    rev = emit(alternate, (; d..., w=z))
    @test endswith(rev.text,
        "((port2[port3.values] .* port4[port3.cells]) .+ exp.(port1)[port3.cells])")
    for g in (groups, [[4,4,2],[6],[6,1,6],[1,1]], [[3]], [fill(2,300),[4]], fill([1,2],301))
        a = sin.(1:length(g))
        inputs = (; z=a, x, groups=g, w=0.25)
        f = emit(weighted, inputs)
        @test f.text == flat.text
        @test f.dims == (sum(length, g),)
        total = emit(totals, inputs)
        @test total.text == summed.text
        @test total.dims == (length(g),)
        @test emit(alternate, (; inputs..., w=a)).text == rev.text
        expected = [exp(a[i]) .+ 0.25 .* x[g[i]] for i in eachindex(g)]
        @test RK.prepare(weighted; want=:y)(values(inputs)...) == expected
        @test RK.prepare(totals; want=:y)(values(inputs)...) ≈ sum.(expected)
        packed = (; inputs..., groups=RK.flatppl_segments(g))
        @test evaluate(f, packed) ≈ reduce(vcat, expected)
        @test evaluate(total, packed) ≈ sum.(expected)
    end
    @test_throws "unaligned ragged inputs" emit(unaligned, (; x, groups, v=[zeros(1),zeros(2),zeros(3)]))
    @test_throws "different cell layouts" emit(paired, (; x, groups, other=reverse(groups)))
    @test_throws "lazy branch" emit(guarded, (; x, groups, w=-1.0))
    @test_throws ArgumentError emit(weighted, (; d..., w=z))
    # An integer that all cells share scales their entries as Julia does.
    for w in (1, -2, 0), g in (groups, [[4,4,2],[6]])
        inputs = (; z=z[1:length(g)], x, groups=g, w)
        packed = (; inputs..., groups=RK.flatppl_segments(g))
        @test evaluate(emit(weighted, inputs), packed) ≈ reduce(vcat, RK.prepare(weighted; want=:y)(values(inputs)...))
        @test evaluate(emit(totals, inputs), packed) ≈ RK.prepare(totals; want=:y)(values(inputs)...)
    end
    @test_throws ArgumentError emit(weighted, (; d..., z=[1.,2.]))
    @test_throws ArgumentError emit(weighted, (; d..., groups=[[1],Int[],[1]]))
    @test_throws ArgumentError emit(weighted, (; d..., groups=[[1],[7],[1]]))
end

end

module FlatPPLIndexedColumnTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel scaled(A, tau, rows) = begin
    b = A .* tau[1]
    y = b[rows, 1]
end
@kernel chosen(A, rows, k) = y = A[rows, k]
@kernel explicit(A, rows, k) = y = getindex(A, rows, k)
@kernel bycolumn(A, rows, k) = begin
    y = plate(k) do j
        A[rows, j]
    end
end
@kernel packed_row(x, m, n, g) = y = reshape(x, m, n)[2, g]
@kernel byrow(A, rows, k) = begin
    y = plate(rows) do i
        A[i, k]
    end
end
@kernel endpoint(x) = begin
    y = plate(x) do v
        +identity(v)
    end
end
@kernel unary(x) = y = +x

emit(f, d) = RK.flatppl_source(f, d; want=:y, name=:predict)

@testset "Row positions in one matrix column" begin
    A = [0.2 0.1; -0.3 0.5; 0.9 -0.4]
    rows = [2,2,1,2,3,1]
    args = (; A=A[:,1:1], tau=[0.7], rows)
    f = emit(scaled, args)
    @test endswith(f.text, "(port1 .* port2[1])[:, 1][port3]")
    @test f.dims == (6,)
    @test RK.prepare(scaled; want=:y)(values(args)...) == A[rows,1] .* 0.7
    @test evaluate(f, args) == A[rows,1] .* 0.7
    @test emit(scaled, (; args..., rows=repeat(rows,100))).text == f.text
    for spec in (chosen, explicit, byrow)
        src = emit(spec, (; A, rows, k=2))
        @test endswith(src.text, "port1[:, port3][port2]")
        @test src.dims == (6,)
        @test RK.prepare(spec; want=:y)(A,rows,2) == A[rows,2]
        @test evaluate(src, (; A, rows, k=2)) == A[rows,2]
        @test emit(spec, (; A=ones(7,3), rows=[7], k=1)).text == src.text
        for bad in ([0,1],[4,2])
            @test_throws "index outside" emit(spec, (; A, rows=bad, k=1))
        end
        for k in (0,3)
            @test_throws "column index outside" emit(spec, (; A, rows, k))
        end
    end
    @test emit(chosen, (; A, rows=2, k=1)).dims == ()
    @test_throws ArgumentError emit(chosen, (; A, rows=[1.0], k=1))
    @test_throws ArgumentError emit(chosen, (; A, rows, k=[1]))
end

@testset "Column positions in one matrix row" begin
    A = [0.2 0.1 0.9; -0.3 0.5 -0.4]
    k = [3,1,3,2]
    for spec in (chosen, explicit, bycolumn)
        src = emit(spec, (; A, rows=2, k))
        @test endswith(src.text, "port1[port2, :][port3]")
        @test src.dims == size(k)
        @test RK.prepare(spec; want=:y)(A, 2, k) == A[2,k]
        @test evaluate(src, (; A, rows=2, k)) == A[2,k]
        for g in ([1], repeat(k, 100))
            other = emit(spec, (A=ones(3,5), rows=1, k=g))
            @test other.text == src.text
            @test other.dims == size(g)
        end
        for r in (0,3)
            @test_throws "row index outside" emit(spec, (; A, rows=r, k))
        end
        for bad in ([0,1],[4,2])
            @test_throws "index outside" emit(spec, (; A, rows=1, k=bad))
        end
    end
    d = (x=vec(A), m=2, n=3, g=k)
    @test endswith(emit(packed_row, d).text, "colstack(splitblocks(port1, port2))[2, :][port4]")
    @test RK.prepare(packed_row)(values(d)...) == A[2,k]
    @test evaluate(emit(packed_row, d), d) == A[2,k]
end

@testset "Unary plus on a mapped real preserves each value" begin
    for x in ([-0.0], [-0.5, 0.4], ones(501))
        src = emit(endpoint, (; x))
        @test src.dims == size(x)
        @test isequal(RK.prepare(endpoint; want=:y)(x), x)
        @test isequal(evaluate(src, (; x)), x)
    end
    @test evaluate(emit(unary, (x=2.0,)), (x=2.0,)) == 2.0
    @test_throws ArgumentError emit(unary, (x=true,))
end

end

module FlatPPLVectorLiteralTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel scales(phi, r, v1, v2) = begin
    y = Float64[1.0, 0.5 * sqrt(phi[1] * r / v1), 0.5 * sqrt(phi[2] * r / v2)]
end
@kernel inferred(phi, r, v1, v2) = begin
    y = [1.0, 0.5 * sqrt(phi[1] * r / v1), 0.5 * sqrt(phi[2] * r / v2)]
end
@kernel constructed(phi, r, v1, v2) = begin
    y = Base.vect(1.0, 0.5 * sqrt(phi[1] * r / v1), 0.5 * sqrt(phi[2] * r / v2))
end
@kernel prefix(x) = y = cumsum(x)
@kernel selected_prefix(x, g) = y = cumsum(vcat(0.0, x))[g]
@kernel standardize(a, b, x) = y = x ./ Core.Float64[a, b]
@kernel pick(a, b, i) = y = Float64[a, b, a][i]
@kernel one_real(a) = y = Float64[a]
@kernel one_index(a) = y = [a]
@kernel lookup(Float64, i) = y = Float64[i]
@kernel nested(a, b) = y = [a, b]
@kernel perrow(z) = begin
    y = plate(z) do a
        [a, a]
    end
end

emit(k, d) = RK.flatppl_source(k, d; want=:y, name=:f)

@testset "Computed entries in a real vector literal" begin
    args = (; phi=[0.3, 0.7], r=0.61, v1=0.33, v2=0.25)
    typed = emit(scales, args)
    @test typed.dims == (3,)
    @test typed.inputs == [:phi, :r, :v1, :v2]
    @test typed.constants == ["f_c1"=>1.0, "f_c2"=>0.5, "f_c3"=>0.5]
    @test endswith(typed.text, "[bound.f_c1, (bound.f_c2 * sqrt(((port1[1] * port2) / port3))), " *
                              "(bound.f_c3 * sqrt(((port1[2] * port2) / port4)))]")
    for spec in (scales, inferred, constructed)
        for d in (args, (; phi=[0.6, 0.4], r=0.28, v1=1.5, v2=0.83))
            src = emit(spec, d)
            @test src.text == typed.text
            @test src.constants == typed.constants
            expected = [1.0; 0.5 .* sqrt.(d.phi .* d.r ./ [d.v1, d.v2])]
            @test RK.prepare(spec; want=:y)(values(d)...) == expected
            @test evaluate(src, d) == expected
        end
        @test_throws "index outside" emit(spec, (; args..., phi=[1.0]))
    end
    @test endswith(emit(standardize, (a=1.0,b=2.0,x=[0.1,-0.5])).text,
                   "(port3 ./ [port1, port2])")
    @test_throws "unequal vector lengths" emit(standardize, (a=1.0,b=2.0,x=ones(3)))
    @test endswith(emit(one_real, (a=1.5,)).text, "[port1]")
    @test endswith(emit(one_index, (a=2,)).text, "[port1]")
    @test endswith(emit(lookup, (Float64=[1.0,3.0],i=2)).text, "port1[port2]")
    short = emit(pick, (a=-0.5,b=0.7,i=[3,2,1,1]))
    @test endswith(short.text, "[port1, port2, port1][port3]")
    @test short.dims == (4,)
    long = emit(pick, (a=0.8,b=-0.2,i=repeat([1,3,2], 200)))
    @test long.dims == (600,)
    @test long.text == short.text
    @test_throws "index outside" emit(pick, (a=1.0,b=2.0,i=[4]))
    @test_throws ArgumentError emit(nested, (a=[1.0],b=[2.0]))
    @test_throws ArgumentError emit(nested, (a=1.0,b=2))
    @test_throws ArgumentError emit(one_real, (a=2,))
    # A cell that returns such a vector is a FlatPPL function over the cells.
    rows = emit(perrow, (z=[1.0,2.0],))
    @test rows.text == "f_cell1(arg1) = [arg1, arg1]\nf(port1) = joinblocks(broadcast(f_cell1, port1))"
    @test rows.dims == (4,)
    @test reduce(vcat, RK.prepare(perrow; want=:y)([1.0,2.0])) == [1.0,1.0,2.0,2.0]
    @test evaluate(rows, (z=[1.0,2.0],)) == [1.0,1.0,2.0,2.0]
end

@testset "A cumulative sum keeps the operand's axis" begin
    @test_throws "cumsum requires a real vector" emit(prefix, (x=[1, 2],))
    for x in ([0.7], [0.2,-0.5,0.3], sin.(1:600))
        src = emit(prefix, (; x))
        @test src.text == "f(port1) = cumsum(port1)"
        @test src.dims == size(x)
        @test RK.prepare(prefix)(x) == cumsum(x)
        @test evaluate(src, (; x)) == cumsum(x)
        g = [length(x)+1,1,2,2]
        cut = emit(selected_prefix, (; x, g))
        @test endswith(cut.text, "cumsum(cat([bound.f_c1], port1))[port2]")
        @test cut.dims == size(g)
        @test RK.prepare(selected_prefix)(x, g) == cumsum([0.0; x])[g]
        @test evaluate(cut, (; x, g)) == cumsum([0.0; x])[g]
        @test_throws "index outside" emit(selected_prefix, (; x, g=[length(x)+2]))
    end
end

end

module FlatPPLScanRecordTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, scan, plate
@kernel trajectory(z, phi) = begin
    h0 = z[1]
    g0 = z[2]
    states = scan(2:(length(z) - 1), view(z, 3:length(z)); init=(h1=h0,g1=g0)) do prev, t, e
        h = phi * prev.h1 + e
        g = prev.g1 + h
        ((h1=h, g1=g), (h=h, g=g))
    end
    rest = plate(states) do row
        row.g
    end
    y = vcat([g0], rest)
end
@kernel projected(z, a, b) = begin
    rows = scan(z; init=(; u=a, v=b), include_init=true) do prev, x
        u = prev.u + x
        v = prev.v - u
        state = (;u,v)
        (state, state)
    end
    y = plate(rows) do r
        r.v
    end
end
@kernel firstcolumn(z, a, b, phi) = begin
    rows = scan(z; init=(left=a,right=b)) do s, x
        h = s.left * phi + x
        g = s.right + h
        ((left=h,right=g), (total=g,position=h))
    end
    y = plate(rows) do r
        r.position
    end
end
@kernel scalar(z, a, b) = begin
    y = scan(z; init=(u=a, v=b)) do s, x
        u = s.u + x
        v = s.v + u
        ((u=u,v=v), v)
    end
end

@kernel different(z, a, b) = begin
    y = scan(z; init=(u=a, v=b)) do s, x
        u = s.u + x
        v = s.v + u
        ((u=u, v=v), u - v)
    end
end
@kernel renamed(z, a, b) = begin
    y = scan(z; init=(u=a, v=b)) do s, x
        u = s.u + x
        v = s.v + u
        ((u=u, other=v), u)
    end
end
@kernel single(z, a) = begin
    y = scan(z; init=(v=a,)) do s, x
        v = s.v + x
        ((v=v,), v)
    end
end

emit(k, data) = RK.flatppl_source(k, data; want=:y, name=:path)

@testset "FlatPPL scan with named state and output fields" begin
    z = [0.12, 0.6, -0.3, 0.23, 0.1, -0.4]
    src = emit(trajectory, (; z, phi=0.4))
    @test src.dims == (5,)
    @test src.inputs == [:z, :phi]
    @test isempty(src.constants)
    @test count("scan(", src.text) == 1
    @test count("path_step1(state, item, ctx)", src.text) == 1
    @test occursin("v2 = (state.v2 + ((ctx.arg4 * state.v1) + ctx.arg3[item]))", src.text)
    @test occursin("cat([port1[2]], scan(path_step1, record(v1 = port1[1], v2 = port1[2])", src.text)
    @test endswith(src.text, ".v2)")
    prepare_g = RK.prepare(trajectory; want=:y)
    for (x, phi) in ((z, 0.4), (z[1:3], -0.5), (sin.(1:1001), 0.83))
        path = emit(trajectory, (; z=x, phi))
        @test path.text == src.text
        @test path.dims == (length(x) - 1,)
        h, g = x[1], x[2]
        expected = [g]
        for innovation in x[3:end]
            h = phi * h + innovation
            g += h
            push!(expected, g)
        end
        @test prepare_g(x, phi) ≈ expected
        @test evaluate(path, (; z=x, phi)) ≈ expected
    end
    @test_throws ArgumentError emit(trajectory, (; z=z[1:2], phi=0.4))

    args = (; z, a=0.4, b=-0.7)
    # The output tuple reverses the order of the two state fields.
    col = emit(firstcolumn, (; args..., phi=0.25))
    @test endswith(col.text, ".v1")
    @test col.dims == (length(z),)
    seeded = emit(projected, args)
    @test occursin("cat([port3], scan(", seeded.text)
    @test endswith(seeded.text, ".v2)")
    @test seeded.dims == (length(z) + 1,)
    expected = [args.b; args.b .- cumsum(args.a .+ cumsum(z))]
    @test RK.prepare(projected; want=:y)(values(args)...) ≈ expected
    @test evaluate(seeded, args) ≈ expected
    @test endswith(emit(scalar, args).text, ".v2")
    # An output that the carry does not hold becomes one more field of it.
    apart = emit(different, args)
    @test endswith(apart.text, ".value")
    expected = cumsum(args.a .+ cumsum(z)) .* -1 .- args.b .+ args.a .+ cumsum(z)
    @test RK.prepare(different; want=:y)(values(args)...) ≈ expected
    @test evaluate(apart, args) ≈ expected
    @test_throws "changed scan fields" emit(renamed, args)
    @test_throws "fields that are real numbers" emit(scalar, (; args..., b=1))
    @test_throws ArgumentError emit(scalar, (; args..., a=[1.0]))
    @test_throws "empty input" emit(scalar, (; args..., z=Float64[]))
    @test endswith(emit(single, (; z, a=0.4)).text, "scan(path_step1, port2, port1)")
end

end

module FlatPPLBranchTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate

@kernel density(x, s) = begin
    u = log(s)
    y = x < 0 ? -Inf : -u - x / s
end
@kernel uniform(x, a, b) = begin
    width = b - a
    valid = (a < b) & (x >= a) & (x <= b)
    y = valid ? -log(width) : -Inf
end
@kernel nested(x, s) = begin
    y = plate(x) do t
        t <= 0 ? -Inf : (s > 0 ? log(t / s) : log(t))
    end
end
@kernel shortcircuit(x, s) = y = x > 0 && log(x) < s ? x : s
@kernel joined(x) = y = x < 1.0 ? x - 1.0 : log(x)
@kernel invalid_read(x, i) = y = i > 0 ? log(x[i]) : -Inf
@kernel invalid_call(flag, x) = y = flag ? error(x) : x
@kernel failing_call(x) = y = x > 0 ? error(x) : x
@kernel other_call(flag, x) = y = flag ? cbrt(x) : x

# A composed kernel is inlined into the arm as a `let` with its argument
# bindings, its type checks and its recipes as locals.
@kernel gaussian(x::Float64, m::Float64, s::Float64) = begin
    weight::Float64 = log(s)
    z::Float64 = (x - m) / (s == 0 && x == m ? 1.0 : s)
    value::Float64 = -0.5 * log(2π) - weight - 0.5 * z^2
    return value
end
@kernel observations(x, m, s) = begin
    y = plate(x, m) do xi, mi
        s > 0 ? gaussian(xi, mi, s) : -Inf
    end
end
@kernel single(x, m, s) = y = s > 0 ? gaussian(x, m, s) : -Inf
const prepared_gaussian = RK.prepare(gaussian)
@kernel prepared_arm(x, m, s) = y = s > 0 ? prepared_gaussian(x, m, s) : -Inf
@kernel two_kernels(x, m, s) = begin
    y = s > 0 ? (x > 0 ? gaussian(log(x), m, s) - log(x) : -Inf) : gaussian(x, m, 1.0)
end

# Helpers in an arm are read like the arm that calls them.
half_square(z) = 0.5 * z^2
@kernel helped(x, s) = y = s > 0 ? -log(s) - half_square(x / s) : -Inf
@kernel unhelped(x, s) = y = s > 0 ? -log(s) - 0.5 * (x / s)^2 : -Inf
endless(x) = endless(x)
@kernel recursive_arm(x) = y = x > 0 ? endless(x) : x
translated(x) = log(x)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(translated), args) =
    ReactiveKernelsFlatPPL._FlatPPL.Term("log($(only(args)))", Float64)
@kernel translated_arm(x) = y = x > 0 ? translated(x) : x
@kernel literals(x) = y = x > 0 ? 2 * identity(x) - ifelse(x > 1.0, 1 - x, x / 4) : x
log_max() = log(floatmax(Float64))
soften(x) = x > 1.0 ? log(x) : x * x
@kernel nested_cells(x) = begin
    y = plate(x) do xi
        xi > 0 ? soften(soften(soften(soften(xi)))) : 0.0
    end
end
@kernel deeper_cells(x) = begin
    y = plate(x) do xi
        xi > 0 ? soften(soften(soften(soften(soften(soften(xi)))))) : 0.0
    end
end
@kernel signed(x) = y = x > 0 ? x : sign(x)
@kernel signs(x) = y = sign.(x)
@kernel bounded(x) = y = x > 0 ? min(x, log_max()) / log_max() : 0.0
@kernel integer_arm(x, k) = y = x > 0 ? k * x : x
@kernel integer_offset(x, k) = y = x > 0 ? x - k : x

emit(f, inputs) = RK.flatppl_source(f, inputs; want=:y)

@testset "Support guards protect the operands of scalar arithmetic" begin
    d = RK.prepare(density; want=:y)
    @test d(-1.0, 0.5) == -Inf
    @test d(0.0, 0.5) == -log(0.5)
    @test d(2.0, 0.5) == -log(0.5) - 4.0
    src = emit(density, (x=-1.0, s=0.5))
    for x in (-1.0, 0.0, 2.0)
        @test evaluate(src, (; x, s=0.5)) == d(x, 0.5)
    end
    @test isempty(src.constants) # Infinity is a target value, never a JSON field.
    @test occursin("ifelse(((port1 <= 0) && !(0 <= port1)), (-inf),", src.text)
    @test occursin(" / ifelse(", src.text)
    @test src.text == emit(density, (x=2.0, s=1.5)).text

    u = RK.prepare(uniform; want=:y)
    @test u(0.0, 1.0, -1.0) == -Inf
    @test u(0.0, 0.0, 1.0) == 0.0
    bounded = emit(uniform, (x=0.0, a=1.0, b=-1.0))
    @test evaluate(bounded, (x=0.0, a=1.0, b=-1.0)) == -Inf
    @test evaluate(bounded, (x=0.0, a=0.0, b=1.0)) == 0.0
    @test occursin("log(ifelse(", bounded.text)
    @test bounded.text == emit(uniform, (x=0.0, a=0.0, b=1.0)).text

    xs = [-2.0, 0.0, 1.0, 4.0]
    @test RK.prepare(nested; want=:y)(xs, 0.0) == [-Inf, -Inf, 0.0, log(4.0)]
    cells = emit(nested, (x=xs, s=0.0))
    @test cells.dims == (4,)
    @test evaluate(cells, (x=xs, s=0.0)) == [-Inf, -Inf, 0.0, log(4.0)]
    @test count("log.(ifelse.(", cells.text) == 2
    @test occursin(".&&", cells.text)
    @test occursin("./ ifelse.(", cells.text)
    for data in ([-1.0], ones(1000), repeat(xs, 50))
        other = emit(nested, (x=data, s=2.0))
        @test other.text == cells.text
        @test other.dims == size(data)
    end
    @test RK.prepare(shortcircuit)(-1.0, 0.5) == 0.5
    args = (x=-1.0, s=0.5)
    @test evaluate(emit(shortcircuit, args), args) == 0.5
    @test occursin("log(ifelse(", emit(shortcircuit, (x=-1.0, s=0.5)).text)
    # Both slopes are 1 at the join. Keep the false
    # arm's derivative even where its protected log input equals 1.
    @test RK.prepare(joined)(1.0) == 0.0
    tie = emit(joined, (x=1.0,))
    @test evaluate(tie, (x=1.0,)) == 0.0
    @test occursin("(port1 <= bound.kernel_c1) && !(bound.kernel_c1 <= port1)", tie.text)
    @test tie.text == emit(joined, (x=-2.0,)).text
end

@testset "Arithmetic cannot make an invalid read or an effect safe" begin
    # CONTRIBUTING.md, Lazy branches. FlatPPL ifelse evaluates both operands.
    @test RK.prepare(invalid_read)([2.0], 0) == -Inf
    read = (x=[2.0], i=0)
    @test evaluate(emit(invalid_read, read), read) == -Inf
    @test_throws BoundsError RK.prepare(invalid_read)([2.0], 2)
    @test_throws "not proven inside 1:1" emit(invalid_read, (x=[2.0], i=2))
    @test RK.prepare(invalid_call)(false, 0.5) == 0.5
    # The bound flag settles whether the arm that throws would run, like a
    # bound index above. A real cannot, because the target has no exceptions.
    @test emit(invalid_call, (flag=false, x=0.5)).text == "kernel(port1, port2) = port2"
    args = (flag=false, x=0.5)
    @test evaluate(emit(invalid_call, args), args) == 0.5
    @test_throws "a check fails for these inputs" emit(invalid_call, (flag=true, x=0.5))
    @test_throws "FlatPPL has no exceptions" emit(failing_call, (; x=-0.5))
    @test_throws "lazy branch: unsupported call" emit(other_call, (flag=false, x=0.5))
end

@testset "A kernel call in an arm keeps its locals, checks and laziness" begin
    normal(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2
    xs, ms = [0.1, 0.2, -0.3], [-0.5, 0.0, 0.5]
    @test RK.prepare(observations; want=:y)(xs, ms, 0.7) ≈ normal.(xs, ms, 0.7)
    @test RK.prepare(observations; want=:y)(xs, ms, -1.0) == fill(-Inf, 3)
    src = emit(observations, (x=xs, m=ms, s=0.7))
    @test src.dims == (3,)
    @test evaluate(src, (x=xs, m=ms, s=0.7)) ≈ normal.(xs, ms, 0.7)
    @test evaluate(src, (x=xs, m=ms, s=-1.0)) == fill(-Inf, 3)
    # The logarithm and the division belong to the arm. Neither may see
    # the invalid scale that the guard excludes.
    @test !occursin("log(port3)", src.text)
    @test occursin("log(ifelse(", src.text)
    @test occursin("./ ifelse.(", src.text)
    # Neither the number of rows nor the selected arm changes the source.
    for (n, s) in ((1, 0.7), (3, -1.0), (1000, 2.0))
        other = emit(observations, (x=sin.(1:n), m=cos.(1:n), s))
        @test (other.text, other.constants) == (src.text, src.constants)
        @test other.dims == (n,)
    end
    scalar = emit(single, (x=0.1, m=-0.5, s=0.7))
    @test scalar.dims == ()
    @test scalar.text == emit(single, (x=0.1, m=-0.5, s=-1.0)).text
    # A prepared kernel is a third form of the same call.
    @test emit(prepared_arm, (x=0.1, m=-0.5, s=0.7)).text == scalar.text
    @test_throws "authored argument x" emit(prepared_arm, (; x=1, m=-0.5, s=-1.0))
    k = RK.prepare(two_kernels; want=:y)
    @test k(2.0, 0.3, 0.5) ≈ normal(log(2.0), 0.3, 0.5) - log(2.0)
    @test k(-2.0, 0.3, 0.5) == -Inf
    @test k(-2.0, 0.3, 0.0) ≈ normal(-2.0, 0.3, 1.0)
    nested = emit(two_kernels, (x=2.0, m=0.3, s=0.5))
    for (x, s) in ((2.0, 0.5), (-2.0, 0.5), (-2.0, 0.0))
        @test evaluate(nested, (; x, m=0.3, s)) ≈ k(x, 0.3, s)
    end
    # Each logarithm of x reads the outer and the inner guard.
    @test !occursin("log(port1)", nested.text)
    # Julia rejects an integer when the arm runs. The target cannot throw
    # from one arm, so that program is refused for either value of s.
    for s in (0.7, -1.0)
        @test_throws "authored argument x" emit(single, (; x=1, m=-0.5, s))
    end
end

@testset "A helper call in an arm is read under the guard" begin
    src = emit(helped, (x=0.1, s=0.7))
    # The helper takes the condition as its last argument. Substituting the
    # arguments gives the arm written out by hand.
    guard = "((0 <= port2) && !(port2 <= 0))"
    ratio = "(ifelse($guard, port1, 1.0) / ifelse($guard, port2, 1.0))"
    definition, main = split(src.text, "\n")
    signature, body = split(definition, " = "; limit=2)
    @test signature == "kernel_helper1(arg1, active)"
    body = replace(body, r"\bactive\b" => guard, r"\barg1\b" => ratio)
    written = emit(unhelped, (x=0.1, s=0.7))
    @test replace(main, "kernel_helper1($ratio, $guard)" => body) == written.text
    @test src.constants == written.constants
    @test !occursin("log(port2)", src.text) && !occursin("/ port2", src.text)
    @test_throws "recursive helper" emit(recursive_arm, (; x=-1.0))
    # RK cannot protect log inside text that a package supplies.
    @test_throws "lazy branch: package translation" emit(translated_arm, (; x=-1.0))
    @test RK.prepare(literals; want=:y).((2.0, 0.5, -1.0)) == (5.0, 0.875, -1.0)
    lit = emit(literals, (; x=0.5))
    @test map(x -> evaluate(lit, (; x)), (2.0, 0.5, -1.0)) == (5.0, 0.875, -1.0)
    text = lit.text
    @test all(occursin(text), ("ifelse(", ", 2.0, ", "(1.0 - ", ", 4.0, "))
    # The bound on a log scale in the distribution kernels.
    @test RK.prepare(bounded; want=:y).((800.0, 2.0, -1.0)) == (1.0, 2 / log(floatmax()), 0.0)
    text = emit(bounded, (; x=2.0))
    @test map(x -> evaluate(text, (; x)), (800.0, 2.0, -1.0)) == (1.0, 2 / log(floatmax()), 0.0)
    @test last.(text.constants) == [floatmax(), floatmax(), 0.0]
    @test !occursin("(port1, log", text.text)
    # A nested call takes its operand and the condition as arguments, so
    # each level adds one function instead of doubling the text.
    four, six = (emit(k, (; x=[1.5, -0.5])).text for k in (nested_cells, deeper_cells))
    @test count("\n", six) == count("\n", four) + 2 == 5
    @test length(six) < 2 * length(four)
    @test occursin("active) = ifelse(", four)
    # The sign of a zero or NaN is the value itself, with derivative zero.
    @test emit(signs, (; x=[-2.0, 0.0])).text ==
        "kernel_sign1(x) = ifelse((x <= 0) && !(0 <= x), -1.0, " *
        "ifelse((0 <= x) && !(x <= 0), 1.0, x * 0.0))\n" *
        "kernel(port1) = kernel_sign1.(port1)"
        xs = [-2.0, -0.0, 0.0, 0.5, NaN]
        @test isequal(evaluate(emit(signs, (x=xs,)), (x=xs,)), sign.(xs))
    @test endswith(emit(signed, (; x=-2.0)).text, "port1, 1.0)))")
    # An integer input stays an integer beside a real, as outside of an arm.
    @test occursin("port2, 1) * ifelse(", emit(integer_arm, (x=0.5, k=2)).text)
    @test occursin("(port1 - port2)", emit(integer_offset, (x=0.5, k=2)).text)
end

@testset "Locals of an arm stay inside it" begin
    F = ReactiveKernelsFlatPPL._FlatPPL
    x, s, xs = F.Term("x", Float64), F.Term("s", Float64), F.Term("xs", Float64, 3)
    function read_arm(ex)
        F.expr!(F.Context(; name="k"), ex, Dict{Symbol,Any}(:x => x, :s => s, :xs => xs), @__MODULE__, (;))
    end
    zero_or(body) = Expr(:if, :(s > 0), body, 0.0)
    spelled = read_arm(zero_or(:(log(s) + x)))
    @test read_arm(zero_or(:(let u = log(s); u + x end))) == spelled
    @test read_arm(zero_or(quote; u = log(s); u + x end)) == spelled
    # Both arms can use the same name, and a later binding is a new one.
    both = Expr(:if, :(s > 0), quote; u = log(s); u + x end, quote; u = x + x; u - s end)
    @test read_arm(both) == read_arm(Expr(:if, :(s > 0), :(log(s) + x), :((x + x) - s)))
    @test read_arm(quote; $both; u = x; u end) === x
    # So can a second branch, since nothing after the first may read it.
    @test read_arm(:($both + $both)) == read_arm(:($(spell = Expr(:if, :(s > 0),
        :(log(s) + x), :((x + x) - s))) + $spell))
    # An elseif is the branch that its else arm would hold.
    chain(head) = Expr(:if, :(s > 0), :(log(s)), Expr(head, :(x > 0), :(log(x)), :x))
    @test read_arm(chain(:elseif)) == read_arm(chain(:if))
    # One arm alone does not define a value for the code after the branch.
    @test_throws "uninitialized local u" read_arm(quote; $(zero_or(both.args[2])); u end)
    # An arm can replace a value or name a whole vector that it does not read.
    @test read_arm(zero_or(quote; x = s; x end)) == read_arm(zero_or(:s))
    @test read_arm(zero_or(quote; u = x; u = s; u end)) == read_arm(zero_or(:s))
    @test read_arm(zero_or(:(let u = xs; x end))) == read_arm(zero_or(:x))
    # A scoped arm rejects what a one-line arm rejects.
    for (message, body) in (
            "reassignment of x" => :(let; x = s; x end),
            "uninitialized local u" => :(let; u = u; u end),
            "nested assignment" => quote; u = (v = x); u + v end,
            "local conversion of u" => :(let; local u::$(Int); u = x; u end),
            "lazy branch: read of an array" => :(let u = x[1]; u end),
            "not proven inside 1:3" => :(let u = xs[4]; u end),
            "lazy branch: deferred expression" => :(let u = [x, s][1]; u end),
            "assignment to xs[1]" => quote; xs[1] = x; x end,
            "arms with different shapes" => :(let u = xs; u end),
            "lazy branch: unsupported call" => quote; u = error(x); u end,
            "without a value" => quote; u = x; local v::$(Float64) end)
        @test_throws message read_arm(zero_or(body))
    end
    check(f) = Expr(:call, GlobalRef(RK, :_input_check), QuoteNode(f), :x)
    typed(T) = RK._AuthoredInputCheck{T,:x}()
    @test read_arm(zero_or(Expr(:block, check(typed(Float64)), :(log(s) + x)))) == spelled
    @test_throws "authored argument x" read_arm(zero_or(Expr(:block, check(typed(Int)), :x)))
    # A check of a value may throw, so an unused arm cannot hold one.
    @test_throws "non-authored check" read_arm(zero_or(Expr(:block, check(isfinite), :x)))
end

end

module FlatPPLGuardedReadTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate, scan

@kernel scalar_read(x, i, fallback) = y = i > 0 ? log(x[i]) : fallback
@kernel real_guard(x, a, i) = y = a > 0.0 ? a * x[i] : a
# Each arm reads one array at a position outside the other.
@kernel timeline(x, past) = begin
    H = length(past)
    y = plate(1:(H + length(x))) do s
        s - H >= 1 ? x[s - H] : past[s]
    end
end
@kernel by_group(x, b, g) = begin
    y = plate(x, g) do xi, k
        1 <= k <= length(b) ? xi * b[k] : xi
    end
end
@kernel through(x, idx, i) = y = i > 0 ? x[idx[i]]^2 : 0.0
@kernel by_row(M, r, c) = begin
    y = plate(r) do i
        i > 0 ? M[i, c] : 0.0
    end
end
@kernel second_or_first(x) = y = length(x) >= 2 ? x[2] : x[1]
# The interval of t alone is far wider than 1:T.
@kernel long_format(R, P) = begin
    T = div(length(R), P)
    y = plate(1:length(R)) do i
        g = div(i - 1, T) + 1
        t = i - (g - 1) * T
        t > 1 ? R[(g - 1) * T + t - 1] : R[(P - g) * T + t]
    end
end
@kernel nested_read(x, b, g) = begin
    y = plate(x, g) do xi, k
        k > 0 ? (xi > 0 ? log(xi) * b[k] : b[k]) : xi
    end
end
@kernel chase(xs, next) = begin
    y = scan(xs; init=1) do k, x
        n = next[k]
        (n, n)
    end
end
@kernel count_up(xs) = begin
    y = scan(xs; init=1) do k, x
        n = k + 1
        (n, n)
    end
end

emit(f, inputs) = RK.flatppl_source(f, inputs; want=:y)
native(f, inputs) = RK.prepare(f; want=:y)(values(inputs)...)
const outside = "is not proven inside"

@testset "A selected read must be inside the array" begin
    x = [1.0, 2.0]
    read = emit(scalar_read, (; x, i=2, fallback=0.7))
    guard = "((0 <= port2) && !(port2 <= 0))"
    @test occursin("port1[ifelse($guard, port2, 1)]", read.text)
    @test native(scalar_read, (; x, i=0, fallback=0.7)) == 0.7
    @test evaluate(read, (; x, i=0, fallback=0.7)) == 0.7
    @test evaluate(read, (; x, i=2, fallback=0.7)) == log(2.0)
    # Neither the selected arm nor the length changes the source.
    for (n, i) in ((2, 0), (2, -5), (1, 0), (500, 499))
        @test emit(scalar_read, (; x=ones(n), i, fallback=0.7)).text == read.text
    end
    @test_throws BoundsError native(scalar_read, (; x, i=3, fallback=0.7))
    @test_throws outside emit(scalar_read, (; x, i=3, fallback=0.7))
    # The sign of a real parameter is unknown, so its arm can be selected.
    @test native(real_guard, (; x, a=-0.5, i=0)) == -0.5
    @test_throws outside emit(real_guard, (; x, a=-0.5, i=0))
    @test emit(real_guard, (; x, a=-0.5, i=1)).dims == ()
    safe = (; x, a=-0.5, i=1)
    @test evaluate(emit(real_guard, safe), safe) == -0.5
    # A second index is read under the same condition as the first.
    @test native(through, (; x, idx=[2, 9], i=1)) == 4.0
    valid = (; x, idx=[2, 9], i=1)
    @test evaluate(emit(through, valid), valid) == 4.0
    @test emit(through, (; x, idx=[2, 9], i=1)).text == emit(through, (; x, idx=[9], i=0)).text
    @test_throws outside emit(through, (; x, idx=[2, 9], i=2))
    @test emit(second_or_first, (; x)).text == emit(second_or_first, (; x=[1.0])).text
end

@testset "Every cell proves its own index" begin
    lines = emit(timeline, (x=[1.0, 2.0, 3.0], past=[0.5, 0.6]))
    @test lines.dims == (5,)
    for (n, h) in ((1, 5), (40, 1))
        other = emit(timeline, (x=ones(n), past=ones(h)))
        @test (other.text, other.dims) == (lines.text, (n + h,))
    end
    d = (x=[1.0, 2.0, 3.0], b=[0.5, 0.6], g=[0, 2, 7])
    @test native(by_group, d) == [1.0, 1.2, 3.0]
    @test evaluate(emit(by_group, d), d) == [1.0, 1.2, 3.0]
    @test emit(by_group, d).text == emit(by_group, (x=[1.0], b=[0.5], g=[1])).text
    @test_throws outside emit(nested_read, d)
    @test emit(nested_read, (; d..., g=[0, 2, -7])).dims == (3,)
    M = [1.0 2.0; 3.0 4.0]
    # The column is shared by all cells, and is read only if one selects it.
    @test occursin("ifelse(lany(", emit(by_row, (; M, r=[0, 2], c=2)).text)
    @test native(by_row, (; M, r=[0, 0], c=7)) == [0.0, 0.0]
    absent = (; M, r=[0, 0], c=7)
    @test evaluate(emit(by_row, absent), absent) == [0.0, 0.0]
    @test emit(by_row, (; M, r=[0, 0], c=7)).text == emit(by_row, (; M, r=[0, 2], c=2)).text
    @test_throws outside emit(by_row, (; M, r=[0, 3], c=2))
    @test_throws outside emit(by_row, (; M, r=[0, 2], c=3))
    @test native(long_format, (R=[1.0, 2.0, 3.0, 4.0], P=2)) == [3.0, 1.0, 1.0, 3.0]
    long = (R=[1.0, 2.0, 3.0, 4.0], P=2)
    @test evaluate(emit(long_format, long), long) == [3.0, 1.0, 1.0, 3.0]
    @test emit(long_format, (R=ones(4), P=2)).text == emit(long_format, (R=ones(15), P=3)).text
    @test_throws outside emit(long_format, (R=ones(5), P=2))
end

@testset "An integer carried by a scan has no known range" begin
    # The seed says nothing about the later steps.
    @test_throws BoundsError native(chase, (xs=[1, 2, 3], next=[2, 9]))
    @test_throws "unverified index" emit(chase, (xs=[1, 2, 3], next=[2, 9]))
    @test native(count_up, (; xs=[7, 7, 7])) == [2, 3, 4]
    d = (; xs=[7, 7, 7])
    @test evaluate(emit(count_up, d), d) == [2, 3, 4]
    @test occursin("= (state + 1)", emit(count_up, (; xs=[7, 7, 7])).text)
end

end

module FlatPPLPatchHistoryTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate, scan

# Several patches in one path. Day t writes P contributions and then P new
# values. A lag reads a seed or an earlier value, at different strides.
@kernel coupled(w, R, past, K) = begin
    H = size(past, 1)
    P = size(past, 2)
    T = div(length(R), P)
    G = length(w)
    width = 2 * P
    seeds = vec(permutedims(past))
    path = scan(1:(T * width); init=0.0, history=seeds) do carry, cell, earlier
        t = div(cell - 1, width) + 1
        offset = H * P + (t - 1) * width
        slot = cell - (t - 1) * width
        g = slot <= P ? slot : slot - P
        result = slot <= P ?
            (0.0, sum(w[s] * earlier[s >= t ? (H + t - s - 1) * P + g : offset - s * width + P + g]
                      for s in 1:min(G, H + t - 1); init=0.0)) :
            let z = R[(g - 1) * T + t] * sum(K[g, h] * earlier[offset + h] for h in 1:P; init=0.0)
                (0.0, z < 0.0 ? 0.0 : (z > 5.0 ? 5.0 : z))
            end
        (result[1], result[2])
    end
    y = plate(1:(T * P)) do i
        g = div(i - 1, T) + 1
        t = i - (g - 1) * T
        path[H * P + (t - 1) * width + P + g]
    end
end
function coupled_loop(w, R, past, K)
    H, P = size(past)
    T = div(length(R), P)
    x = vcat(past, zeros(T, P))
    for t in 1:T
        force = [sum(w[s] * x[H+t-s, g] for s in 1:min(length(w), H + t - 1)) for g in 1:P]
        x[H+t, :] = [clamp(R[(g-1)*T+t] * sum(K[g, :] .* force), 0.0, 5.0) for g in 1:P]
    end
    vec(x[H+1:end, :])
end
function data(P, T, H, G)
    (; w=collect(1.0:G) ./ sum(1:G), R=[1.0 + 0.5cos(i) for i in 1:T*P],
     past=[0.3 + 0.1h + 0.05g for h in 1:H, g in 1:P], K=[g == h ? 0.8 : 0.2 for g in 1:P, h in 1:P])
end

# The same path with the sum as a statement of its own.
@kernel alternating(w, R, past) = begin
    H = size(past, 1)
    P = size(past, 2)
    G = length(w)
    seeds = vec(permutedims(past))
    path = scan(eachindex(R); init=0.0, history=seeds) do carry, cell, earlier
        t = div(cell - 1, P) + 1
        g = cell - (t - 1) * P
        force = sum(w[s] * earlier[(H + t - s - 1) * P + g] for s in 1:min(G, H + t - 1); init=0.0)
        (0.0, R[cell] * force)
    end
    y = path[H * P + 1:end]
end
@kernel wrong_tail(w, x, k) = begin
    path = scan(x; init=0.0, history=w) do c, v, earlier
        (0.0, v)
    end
    y = path[k + 1:end]
end
@kernel left_of_pool(pool, past, g) = begin
    H = size(past, 1)
    y = plate(pool, g) do s, k
        s < 0.0 ? 0.0 : s - sum(log(past[h, k]) for h in 1:H; init=0.0)
    end
end
@kernel block_sum(x, n, first) = begin
    y = plate(first) do k
        k > 0 ? sum(log(x[k + j - 1]) for j in 1:n; init=0.0) : 0.0
    end
end

@kernel guarded_lag(x, past, k) = begin
    H = length(past)
    y = scan(x, eachindex(x); init=0, history=past) do c, v, t, earlier
        (c, t > k ? v * earlier[H + t - k] : v)
    end
end
@kernel parity(x, i) = begin
    y = plate(x, i) do a, k
        isodd(k) ? (isinf(a) ? 0.0 : a) : -a
    end
end
@kernel row_major(M) = y = vec(permutedims(M))
@kernel by_size(x, M) = y = x[div(length(x), size(M, 2))]

emit(k, inputs) = RK.flatppl_source(k, inputs; want=:y)
native(k, inputs) = RK.prepare(k; want=:y)(values(inputs)...)

@testset "Reads of a path at computed positions" begin
    d = data(2, 3, 2, 3)
    a = emit(coupled, d)
    @test a.dims == (6,)
    @test count("scan(", a.text) == 1
    # One sum over the lags and one over the patches. A local that is used
    # several times is passed to a function and not written out again.
    @test count("sum(", a.text) == 2
    for size in ((2, 3, 2, 3), (3, 5, 1, 2), (1, 4, 3, 6), (4, 12, 2, 1))
        other = data(size...)
        @test native(coupled, other) ≈ coupled_loop(values(other)...)
        b = emit(coupled, other)
        @test evaluate(b, other) ≈ coupled_loop(values(other)...)
        @test (b.text, b.constants) == (a.text, a.constants)
        @test b.dims == (size[1] * size[2],)
    end
    # Every position is checked against the arrays it reads, here a K that
    # lacks the second patch.
    @test emit(coupled, (; d..., R=d.R[1:4])).dims == (4,)
    @test_throws "is not proven inside 1:1" emit(coupled, (; d..., K=d.K[1:1, :]))
end

@testset "A guarded lag reads an earlier output or none" begin
    x, past = [1.0, 1.2, 0.8, 1.1], [0.5]
    @test native(guarded_lag, (; x, past, k=2)) == [0.5, 1.0, 1.2, 0.8, 1.1 * 1.2]
    lag = emit(guarded_lag, (; x, past, k=2))
    @test evaluate(lag, (; x, past, k=2)) == [0.5, 1.0, 1.2, 0.8, 1.1 * 1.2]
    @test lag.text == emit(guarded_lag, (; x=ones(9), past=ones(3), k=5)).text
    @test occursin("state.mem[ifelse(", lag.text)
    # A lag of zero reads the output of this very step.
    for k in (0, -1)
        @test_throws "strictly earlier" emit(guarded_lag, (; x, past, k))
    end
end

@testset "A history sum as a statement of its own" begin
    d = (w=[0.5, 0.3, 0.2], R=[1.1, 0.9, 1.2, 1.0], past=[1.0 2.0; 1.5 2.5])
    x = vcat(d.past, zeros(2, 2))
    for t in 1:2, g in 1:2
        x[2+t, g] = d.R[(t-1)*2+g] * sum(d.w[s] * x[2+t-s, g] for s in 1:min(3, t + 1))
    end
    @test native(alternating, d) ≈ [x[3, 1], x[3, 2], x[4, 1], x[4, 2]]
    a = emit(alternating, d)
    @test evaluate(a, d) ≈ [x[3, 1], x[3, 2], x[4, 1], x[4, 2]]
    @test a.dims == (4,)
    @test a.text == emit(alternating, (w=[1.0], R=ones(9), past=ones(2, 3))).text
    # A slice may start at an input, but an input is not the prefix length.
    @test_throws "after the history= prefix" emit(wrong_tail, (w=[1.0], x=[2.0], k=1))
end

@testset "A sum inside an arm of a cell" begin
    d = (pool=[3.0, -1.0, 2.0], past=[1.0 2.0; 1.5 2.5], g=[2, 1, 1])
    @test native(left_of_pool, d) ≈ [3 - log(2) - log(2.5), 0, 2 - log(1.5)]
    a = emit(left_of_pool, d)
    @test evaluate(a, d) ≈ [3 - log(2) - log(2.5), 0, 2 - log(1.5)]
    @test occursin("log(ifelse(data.active, data.", a.text)
    @test a.text == emit(left_of_pool, (pool=ones(2), past=ones(3, 4), g=[4, 1])).text
    # A real condition can select every cell, an integer one is known.
    @test_throws "not proven inside" emit(left_of_pool, (; d..., g=[2, 3, 1]))
    b = (x=[1.0, 2.0, 3.0], n=2, first=[2, 0, 1])
    @test native(block_sum, b) ≈ [log(6), 0, log(2)]
    @test evaluate(emit(block_sum, b), b) ≈ [log(6), 0, log(2)]
    @test emit(block_sum, b).text == emit(block_sum, (x=ones(9), n=4, first=[-7, 6])).text
    @test_throws "not proven inside" emit(block_sum, (; b..., first=[3, 0, 1]))
end

@testset "Index predicates, row order and sizes" begin
    d = (x=[1.0, Inf, 2.0, 3.0], i=[1, 3, 2, -1])
    @test native(parity, d) == [1.0, 0.0, -2.0, 3.0]
    @test evaluate(emit(parity, d), d) == [1.0, 0.0, -2.0, 3.0]
    @test occursin("mod.(", emit(parity, d).text)
    M = [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test native(row_major, (; M)) == 1.0:6.0
    @test evaluate(emit(row_major, (; M)), (; M)) == 1.0:6.0
    @test emit(row_major, (; M)).dims == (6,)
    # A quotient of two sizes has no sign to correct and keeps a fixed shape.
    @test endswith(emit(by_size, (; x=ones(6), M)).text, "port1[div(lengthof(port1), sizeof(port2)[2])]")
end

end

module FlatPPLFunctionInputTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate, scan

@kernel direct(x, f) = y = f(x)
@kernel dotted(x, f) = y = f.(x)
@kernel only_function(f) = y = f(2.0)
@kernel typed(x::Float64, f::Function) = y = f(x)
@kernel cells(x, i, f) = begin
    y = plate(x, i) do a, k
        k > 0 ? f(a, k) : 0.0
    end
end
@kernel grid(x, z, f) = begin
    y = plate(x, reshape(z, 1, :)) do a, b
        f(a, b)
    end
end
@kernel terms(x, k, f) = begin
    y = plate(k) do j
        j > 0 ? sum(f(x[i], j) for i in 1:length(x); init=0.0) : 0.0
    end
end
@kernel steps(x, f) = begin
    y = scan(x; init=0.0) do s, v
        h = f(s, v)
        (h, h)
    end
end
@kernel paths(starts, x, f) = begin
    y = plate(starts) do a
        scan(x; init=a) do s, v
            h = f(s, v)
            (h, h)
        end
    end
end
# One series that writes a pressure and then the infections of its own rule.
@kernel ruled(w, x, past, infect) = begin
    H = length(past)
    G = length(w)
    path = scan(x, eachindex(x); init=0.0, history=past) do total, rate, t, earlier
        pressure = rate * sum(w[s] * earlier[H + t - s] for s in 1:min(G, H + t - 1); init=0.0)
        new = infect(pressure, total, t)
        (total + new, new)
    end
    y = path[H + 1:end]
end
call_twice(f, x) = f(f(x))
@kernel passed_on(x, f) = y = call_twice(f, x)
@kernel mapping(x, f) = y = map(f, x)

double(a) = 2.0 * a
power(a, k) = log(a) * k
decay(s, v) = s * exp(-0.1) + v
saturate(pressure, total, t) = pressure * exp(-0.1 * total) + 0.01 * t
integers_only(a::Int) = 2.0
captured(c) = a -> c * a

emit(k, inputs) = RK.flatppl_source(k, inputs; want=:y)
native(k, inputs) = RK.prepare(k; want=:y)(values(inputs)...)

@testset "A function input is translated where the kernel calls it" begin
    a = emit(direct, (x=1.5, f=double))
    @test evaluate(a, (x=1.5,)) == 3.0
    @test a.inputs == [:x]
    @test a((; x="point.x")) == "kernel(point.x)"
    @test !occursin("port2", a.text)
    @test last.(a.constants) == [2.0]
    # The text belongs to the function. A function of Julia needs no body.
    @test emit(direct, (x=1.5, f=exp)).text == "kernel(port1) = exp(port1)"
    square = (x=1.5, f=x -> x * x)
    @test evaluate(emit(direct, square), square) == 2.25
    @test emit(typed, (x=1.5, f=double)).text == a.text
    @test emit(dotted, (x=[1.0, 2.0], f=double)).dims == (2,)
    # The call selects a method by the argument types, as in Julia.
    reduction = (x=[1.5, 2.0], f=v -> sum(v))
    @test evaluate(emit(direct, reduction), reduction) == 3.5
    @test isempty(emit(only_function, (; f=double)).inputs)
    @test count("kernel_helper", emit(passed_on, (x=1.5, f=double)).text) == 4
    helper = RK.compile_helper(:(shift(x) = x + offset); mod=@__MODULE__, bindings=(; offset=0.5))
    @test last.(emit(direct, (x=1.5, f=helper)).constants) == [0.5]
end

@testset "Loops, branches and sums pass a function through" begin
    x = [1.0, 2.0, 0.5]
    cases = ((cells, (; x, i=[2, 0, 1], f=power), [2log(1.0), 0.0, log(0.5)]),
             (terms, (; x, k=[2, 0], f=power), [0.0, 0.0]),
             (steps, (; x, f=decay), accumulate((s, v) -> s * exp(-0.1) + v, x; init=0.0)))
    for (k, d, expected) in cases
        @test native(k, d) ≈ expected atol=1e-15
        source = emit(k, d)
        @test evaluate(source, d) ≈ expected atol=1e-15
        @test source.dims == (length(expected),)
        @test source.inputs == collect(filter(!=(:f), keys(d)))
    end
    @test emit(grid, (; x, z=[1.0, 2.0], f=decay)).dims == (3, 2)
    @test emit(paths, (; starts=[1.0, 2.0], x, f=decay)).dims == (6,)
    d = (w=[0.6, 0.4], x=x, past=[1.0, 2.0], infect=saturate)
    a = emit(ruled, d)
    @test a.inputs == [:w, :x, :past]
    @test a.text == emit(ruled, (; w=ones(4), x=ones(9), past=[1.0], infect=saturate)).text
    @test evaluate(a, d) ≈ native(ruled, d)
    pressure = (; d..., infect=(p, total, t) -> p)
    @test evaluate(emit(ruled, pressure), pressure) ≈ native(ruled, pressure)
end

@testset "A function without a translation is refused by name" begin
    @test_throws "no source for integers_only" emit(direct, (x=1.5, f=integers_only))
    @test_throws "holds captured values" emit(direct, (x=1.5, f=captured(2.0)))
    @test_throws "non-numeric arguments to map" emit(mapping, (x=[1.0, 2.0], f=double))
end

end

module FlatPPLScalarPromotionTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel

@kernel scale(n) = y = 0.01 * n
@kernel left(n, w) = y = n * w
@kernel right(n, w) = y = w * n
@kernel add(n, w) = y = n + w
@kernel add_right(n, w) = y = w + n
@kernel gather(n, x, w) = y = w * n + x[n]
@kernel bad_index(n, x, w) = y = x[n + w]

emit(k, d) = RK.flatppl_source(k, d; want=:y, name=:scale)

@testset "Real scales and offsets with integer data" begin
    s = emit(scale, (; n=4))
    @test s.dims == ()
    @test s.inputs == [:n]
    # An integer input puts the constants into the text.
    @test isempty(s.constants)
    @test endswith(s.text, "(0.01 * port1)")
    @test emit(scale, (; n=23)).text == s.text
    @test evaluate(s, (; n=4)) == 0.04
    for (k, expr) in ((left, "(port1 * port2)"), (right, "(port2 * port1)"),
                      (add, "(port1 + port2)"), (add_right, "(port2 + port1)"))
        d = (; n=-5, w=0.25)
        src = emit(k, d)
        @test endswith(src.text, expr)
        @test evaluate(src, d) == RK.prepare(k; want=:y)(d.n, d.w)
    end
    x = [1.0, 2.0]
    @test endswith(emit(gather, (; n=2, x, w=0.5)).text, "((port3 * port1) + port2[port1])")
    d = (; n=2, x, w=0.5)
    @test evaluate(emit(gather, d), d) == 3.0
    @test_throws "index outside" emit(gather, (; n=3, x, w=0.5))
    @test_throws ArgumentError emit(bad_index, (; n=1, x, w=1.0))
    @test_throws OverflowError emit(left, (; n=typemax(Int), w=2))
    @test_throws ArgumentError emit(left, (; n=true, w=2.0))
end

end

module FlatPPLPlateScanTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, scan, plate

@kernel packed(ids, seeds, totals, offsets, draws, steps, phi) = begin
    rows = plate(ids, seeds, totals) do i, a, b
        scan(2:steps; init=(h=a, g=b)) do s, t
            h = phi * getproperty(s, :h) + draws[offsets[i] + t - 1]
            g = s.g + h
            ((h=h, g=g), (total=g, position=h))
        end
    end
    y = plate(seeds, rows) do start, path
        positions = plate(path) do row
            row.position
        end
        vcat(Base.vect(start), positions)
    end
end

@kernel totals(a, b, z) = begin
    paths = plate(a, b) do u, v
        scan(z; init=(u=u,v=v), include_init=true) do s, x
            h = s.u + x
            g = s.v + h
            ((u=h, v=g), (u=h, v=g))
        end
    end
    y = plate(paths) do path
        gs = plate(path) do row
            row.v
        end
        sum(gs)
    end
end

@kernel scalar(seed, z) = begin
    y = plate(seed) do a
        scan(z; init=a) do s, x
            h = s + x
            (h, h)
        end
    end
end

@kernel with_history(z, previous) = begin
    n = length(previous)
    y = scan(z, eachindex(z); init=0.0, history=previous) do s, x, t, earlier
        h = earlier[n + t - 1] + x
        (s + h, h)
    end
end

@kernel weighted(ids, seed, z, exposure) = begin
    paths = plate(seed) do a
        scan(z; init=a) do s, x
            h = s + x
            (h, h)
        end
    end
    y = plate(ids, paths) do i, path
        vec(exposure)[i] .* path
    end
end

@kernel endpoints(seed, z, groups, shifts) = begin
    paths = plate(seed) do a
        scan(z; init=a) do s, x
            h = s + x
            (h, h)
        end
    end
    y = plate(paths, groups) do path, indices
        shifted = plate(path, indices) do x, i
            x + shifts[i]
        end
        last(shifted)
    end
end

emit(k, data) = RK.flatppl_source(k, data; want=:y, name=:paths)
function example(n, steps)
    ids = collect(1:n)
    seeds, totals = cos.(ids), sin.(ids)
    offsets = collect(0:n) .* (steps - 1)
    draws = sin.(1:last(offsets))
    (; ids, seeds, totals, offsets, draws, steps, phi=0.25)
end

@testset "FlatPPL scan per plate cell" begin
    src = emit(packed, example(2, 3))
    @test src.dims == (6,)
    @test count("scan(", src.text) == 1
    @test count("broadcast(", src.text) == 2
    @test count("joinblocks(", src.text) == 1
    @test occursin("record(v1 = path.v2, v2 = path.v1)", src.text)
    @test occursin("indicesof(zeros(div(lengthof(port5), lengthof(port4) - 1)))", src.text)
    @test occursin("[port4]", src.text)
    @test occursin("[port5]", src.text)
    f = RK.prepare(packed; want=:y)
    for (n, steps) in ((1, 2), (2, 3), (3, 5), (11, 101))
        data = example(n, steps)
        out = emit(packed, data)
        @test out.dims == (n * steps,)
        @test src.text == out.text
        expected = map(1:n) do i
            path = [data.seeds[i]]
            for t in 2:steps
                push!(path, data.phi * last(path) + data.draws[data.offsets[i]+t-1])
            end
            path
        end
        @test f(values(data)...) ≈ expected
        @test evaluate(out, data) ≈ reduce(vcat, expected)
    end
    data = example(2, 3)
    # An unused tail or overlapping starts invalidate the shape proof.
    # Both reads remain legal and retain the supplied upper bound.
    for other in ((; data..., draws=[data.draws; 1.0]), (; data..., offsets=[0,1,4]))
        @test occursin("indicesof(zeros(port6 - 1))", emit(packed, other).text)
    end
    @test_throws "index outside" emit(packed, (; data..., offsets=[0,3,4]))
    @test_throws "index outside" emit(packed, (; data..., ids=[1,3]))
    @test_throws "unequal vector lengths" emit(packed, (; data..., seeds=[1.0]))
    @test_throws "empty scan" emit(packed, (; data..., steps=1))
    @test_throws "fields that are real numbers" emit(packed, (; data..., totals=[1,2]))

    ab = (; a=[1.0,2.0], b=[0.1,-0.1], z=[0.1,0.3])
    @test emit(with_history, (; z=ab.z, previous=ab.a)).dims == (4,)
    seeded = emit(totals, ab)
    @test seeded.dims == (2,)
    @test occursin("cat([seed.v2], path.v2)", seeded.text)
    @test count("scan(", seeded.text) == 1
    expected = [b + sum(b .+ cumsum(a .+ cumsum(ab.z))) for (a,b) in zip(ab.a,ab.b)]
    @test RK.prepare(totals; want=:y)(values(ab)...) ≈ expected
    @test evaluate(seeded, ab) ≈ expected
    single = emit(scalar, (; seed=ab.a, z=ab.z))
    @test single.dims == (4,)
    @test count("scan(", single.text) == 1
    paths = [a .+ cumsum(ab.z) for a in ab.a]
    @test RK.prepare(scalar; want=:y)(ab.a, ab.z) ≈ paths
    @test evaluate(single, (; seed=ab.a, z=ab.z)) ≈ reduce(vcat, paths)

    data = (; ids=[2,1], seed=ab.a, z=ab.z, exposure=[[1.,2.],[3.,4.]])
    weighted_src = emit(weighted, data)
    @test weighted_src.dims == (4,)
    @test occursin("splitblocks(port4.values", weighted_src.text)
    weighted_paths = [data.exposure[i] .* path for (i,path) in zip(data.ids,paths)]
    @test RK.prepare(weighted; want=:y)(values(data)...) ≈ weighted_paths
    inputs = (; data..., exposure=RK.flatppl_segments(data.exposure))
    @test evaluate(weighted_src, inputs) ≈ reduce(vcat, weighted_paths)
    for exposure in ([[1.0], [1.0,2.0]], [Float64[], Float64[]])
        @test_throws "equal nonempty" emit(weighted, (; data..., exposure))
    end
    @test_throws "unequal vector" emit(weighted, (; data..., exposure=[[1.0],[2.0]]))

    args = (; seed=ab.a, z=ab.z, groups=[[1,2],[2,1]], shifts=[1.0,2.0])
    ends = emit(endpoints, args)
    @test ends.dims == (2,)
    @test occursin("xs[lengthof(xs)]", ends.text)
    @test count("scan(", ends.text) == 1
    @test RK.prepare(endpoints; want=:y)(values(args)...) ≈ [3.4, 3.4]
    @test evaluate(ends, (; args..., groups=RK.flatppl_segments(args.groups))) ≈ [3.4, 3.4]
    @test_throws "equal nonempty" emit(endpoints, (; args..., groups=[[1],[2,1]]))
    @test_throws "index outside" emit(endpoints, (; args..., groups=[[0,1],[2,1]]))
end

end

module FlatPPLHistoryTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, scan

@kernel weighted(w, x, past) = begin
    h = length(past)
    g = length(w)
    path = scan(x, eachindex(x); init=0, history=past) do carry, rate, t, earlier
        force = sum(w[s] * earlier[h+t-s] for s in 1:min(g, h+t-1); init=0.0)
        z = rate * force
        y = z < 0.0 ? 0.0 : (z > 5.0 ? 5.0 : z)
        (carry, y)
    end
    y = path[h+1:end]
end

@kernel lagged(x, past, lag) = begin
    h = length(past)
    y = scan(x, eachindex(x); init=0.0, history=past) do carry, v, t, earlier
        z = v + earlier[h+t-lag]
        (carry + z, z)
    end
end

@kernel unverified(x, past) = begin
    y = scan(x, eachindex(x); init=0, history=past) do c, v, t, earlier
        (c, earlier[2] + v)
    end
end

@kernel unsafe_sum(w, x, past) = begin
    h = length(past)
    g = length(w)
    y = scan(x, eachindex(x); init=0, history=past) do c, v, t, earlier
        a = sum(w[s] * earlier[h+t-s] for s in 1:min(g, h+t); init=0.0)
        (c, a * v)
    end
end

@kernel guarded(x, past) = begin
    y = scan(x, eachindex(x); init=0, history=past) do c, v, t, earlier
        a = v < 0.0 ? 0.0 : earlier[t+1]
        (c, a)
    end
end

emit(k, inputs) = RK.flatppl_source(k, inputs; want=:y, name=:history)

@testset "Seeded vector history" begin
    d = (; w=[0.1,0.2,0.3,0.4], x=[1.0,1.3,1.2,0.9], past=[1.3,2.4])
    a = emit(weighted, d)
    @test RK.prepare(weighted; want=:y)(values(d)...) ≈ [0.5, 1.196, 1.75152, 1.3719168]
    @test evaluate(a, d) ≈ [0.5, 1.196, 1.75152, 1.3719168]
    @test a.dims == (4,)
    @test unique(last.(a.constants)) == [0.0,5.0]
    @test occursin("(arg1 <= bound.history_c1) && !(bound.history_c1 <= arg1)", a.text)
    @test count("scan(", a.text) == count("sum(", a.text) == 1
    @test occursin("state.mem[indicesof(", a.text)
    for (g, n, h) in ((1,1,1), (2,7,5), (11,40,2))
        b = emit(weighted, (; w=ones(g), x=ones(n), past=ones(h)))
        @test (b.text, b.constants, b.inputs) == (a.text, a.constants, a.inputs)
        @test b.dims == (n,)
    end
    lag(k) = (; x=d.x, past=d.past, lag=k)
    @test RK.prepare(lagged; want=:y)(values(lag(2))...) ≈ [1.3,2.4,2.3,3.7,3.5,4.6]
    @test evaluate(emit(lagged, lag(2)), lag(2)) ≈ [1.3,2.4,2.3,3.7,3.5,4.6]
    @test emit(lagged, lag(2)).dims == (6,)
    @test emit(lagged, lag(1)).text == emit(lagged, lag(2)).text
    # A lag k must satisfy 1 <= k <= h for every read to be initialized.
    for k in (-1, 0, 3)
        @test_throws "strictly earlier" emit(lagged, lag(k))
    end
    @test_throws "strictly earlier" emit(unverified, (; d.x, past=[1.0]))
    # h+t permits a read at zero. Never pad an out-of-domain access.
    @test_throws "history=" emit(unsafe_sum, d)
    # Index t+1 is the first seed's successor. With one seed it is the output
    # that this step computes.
    @test RK.prepare(guarded; want=:y)(d.x, d.past) == [1.3, 2.4, 2.4, 2.4, 2.4, 2.4]
    args = (; d.x, d.past)
    @test evaluate(emit(guarded, args), args) == [1.3, 2.4, 2.4, 2.4, 2.4, 2.4]
    @test emit(guarded, (; d.x, d.past)).dims == (6,)
    @test_throws "strictly earlier" emit(guarded, (; d.x, past=[1.3]))
    @test_throws "empty input" emit(weighted, merge(d, (; past=Float64[])))
    @test_throws "empty input" emit(weighted, merge(d, (; x=Float64[])))
end

end

module FlatPPLFoldTests
using ..FlatPPLValues: evaluate, target

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate

@kernel quotient(a, b) = y = div(a, b)
@kernel quotients(a, b) = y = div.(a, b)
@kernel shorter(a, b) = y = min(a, b)
@kernel pairwise_min(a, b) = y = min.(a, b)
@kernel position(x, a, b) = y = x[min(div(a, b), length(x))]
@kernel groups(x, h) = begin
    y = plate(1:(length(x) * h)) do j
        k = div(j - 1, h) + 1
        x[k] * (j - (k - 1) * h)
    end
end

# Exercise an ordered sum in a nested let, including a mapped initializer
# and a previous sum used as a parameter in the next loop.
@kernel moments(x, w) = begin
    y = plate(eachindex(x)) do j
        let a = sum(w[i] * exp(-0.2 * i) for i in 1:length(w); init=x[j])
            let b = sum(-(i * w[i] * exp(-a * i)) for i in 1:length(w); init=0.0)
                b < -2.0 ? -2.0 : b
            end
        end
    end
end
@kernel overrun(x, n) = y = sum(x[i] for i in 1:n; init=0.0)
@kernel filtered(w, x, past) = begin
    h = length(past)
    m = length(w)
    y = plate(eachindex(x)) do t
        sum(w[d+1] * (t-d >= 1 ? x[t-d] : past[h+(t-d)])
            for d in 0:min(m-1,h+t-1); init=0.0)
    end
end
@kernel recent(w, x) = begin
    m = length(w)
    y = plate(eachindex(x)) do t
        sum(w[d+1] * x[t-d] for d in 0:min(m-1,t-1); init=0.0)
    end
end
@kernel wrong_width(w, x, m) = begin
    y = plate(eachindex(x)) do t
        sum(w[d+1] * x[t-d] for d in 0:min(m-1,t-1); init=0.0)
    end
end
@kernel wrong_offset(w, x, past) = begin
    h = length(past)
    m = length(w)
    y = plate(eachindex(x)) do t
        sum(w[d+1] * (t-d >= 1 ? x[t-d] : past[h+(t-d)+1])
            for d in 0:min(m-1,h+t-1); init=0.0)
    end
end

emit(k, data) = RK.flatppl_source(k, data; want=:y, name=:f)

@testset "Checked integer quotients and minima" begin
    src = emit(quotient, (a=7,b=3))
    @test occursin("mod(a, b)", src.text)
    @test emit(quotient, (a=-7,b=3)).text == emit(quotient, (a=7,b=-3)).text == src.text
    divide = target(src)
    for a in (-7, -6, 0, 6, 7), b in (-3, 3)
        @test divide((; a, b)) === div(a, b)
    end
    pairs = (a=[-7, 7, -6, 6], b=[3, -3, -3, 3])
    vector = emit(quotients, pairs)
    @test vector.dims == size(pairs.a)
    @test evaluate(vector, pairs) == div.(pairs.a, pairs.b)
    @test_throws "zero" emit(quotient, (a=7,b=0))
    @test_throws "zero" emit(quotients, (a=[1,2],b=[1,0]))
    @test_throws "overflow" emit(quotient, (a=typemin(Int),b=-1))
    @test_throws "two Int" emit(quotient, (a=2.0,b=1))
    @test_throws "two Int" emit(quotient, (a=2,b=1.0))
    @test_throws "two Int" emit(quotient, (a=true,b=1))
    int = (a=2, b=-3)
    @test evaluate(emit(shorter, int), int) === -3
    # A direct target min would have Julia's values in the test evaluator
    # but the wrong derivative on ties in FlatPPL.
    real_min = emit(shorter, (a=1.3, b=-0.2))
    @test occursin("atan2(a - b, -1.0)", real_min.text)
    minimum_of_pair = target(real_min)
    for a in (-1.0, -0.0, 0.0, 2.0, NaN), b in (-1.0, -0.0, 0.0, 2.0, NaN)
        @test isequal(minimum_of_pair((; a, b)), min(a, b))
    end
    ties = (a=[-0.0, 0.0, 2.0, NaN, 1.0], b=[0.0, -0.0, 2.0, 1.0, NaN])
    tied = emit(pairwise_min, ties)
    @test tied.dims == size(ties.a)
    @test isequal(evaluate(tied, ties), min.(ties.a, ties.b))
    @test tied.text == emit(pairwise_min, (a=[1.0], b=[2.0])).text
    @test_throws "min requires" emit(shorter,(a=2,b=0.5))
    pos = (x=[0.1, 0.2], a=-7, b=-3)
    index = emit(position, pos)
    @test index.dims == ()
    @test evaluate(index, pos) == 0.2
    @test_throws "index outside" emit(position, (x=[0.1,0.2],a=-7,b=3))
    @test_throws "index outside" emit(overrun, (x=[1.0,2.0],n=3))
end

@testset "Ordered sums and lag windows keep their axes" begin
    small = (w=[0.25,0.5,0.25], x=[1.0,2.0], past=[0.5])
    large = (w=fill(0.1,10), x=ones(31), past=ones(16))
    for (k, a, b, steps) in (
            (filtered, small, large, 1),
            (recent, (;small.w, small.x), (;large.w, large.x), 1),
            (moments, (;small.x, small.w), (;large.x, large.w), 2))
        left, right = emit(k,a), emit(k,b)
        @test left.text == right.text
        @test left.dims == (2,)
        @test right.dims == (31,)
        @test count("scan(", left.text) == steps
    end
    a = emit(groups, (x=[0.5],h=2))
    b = emit(groups, (x=[0.5,1.5],h=5))
    @test a.text == b.text
    @test b.dims == (10,)
    @test evaluate(emit(filtered, small), small) == [0.5, 1.125]
    short = (; small.w, small.x)
    @test evaluate(emit(recent, short), short) == [0.25, 1.0]
    @test RK.prepare(filtered; want=:y)(small.w,small.x,small.past) == [0.5,1.125]
    @test RK.prepare(recent; want=:y)(small.w,small.x) == [0.25,1.0]
    @test_throws "lag sum extent" emit(wrong_width, (;small.w,small.x,m=4))
    @test_throws "unverified lag sum" emit(wrong_offset,small)
    @test_throws "empty input" emit(filtered, (;small.w,small.x,past=Float64[]))
end

end

module FlatPPLArrayOperationTests
using ..FlatPPLValues: evaluate

using Test
import ReactiveKernels as RK
using ReactiveKernels: @kernel, plate, scan

@kernel power(r, x) = begin
    y = plate(x) do v
        r .^ v
    end
    total = plate(x) do v
        sum(r .^ v)
    end
end
@kernel decay(dose, z, t) = begin
    y = plate(dose, z, t) do d, a, s
        d .* exp.(-exp(a) .* s)
    end
    total = plate(dose, z, t) do d, a, s
        sum(d .* exp.(-exp(a) .* s))
    end
end
@kernel logs(r, x) = begin
    total = plate(x) do v
        sum(log.(r .* v))
    end
end
@kernel joined(r, z, x, w) = begin
    lead = plate(x) do v
        vcat(r, r .* v)
    end
    every = plate(z, x, w) do a, v, u
        vcat(r, a, v .* u, a * r, u)
    end
    pair = plate(x, w) do v, u
        vcat(v, u)
    end
    nested = plate(z, x) do a, v
        vcat(vcat(v, a) .^ 2.0, v)
    end
    total = plate(x) do v
        sum(exp.(vcat(r, r .* v)))
    end
    width = plate(x) do v
        length(vcat(r, v))
    end
end
@kernel gathered(x, g, w) = begin
    y = plate(g, w) do j, u
        x[j] ./ u .- u
    end
end
@kernel columns(x, w) = begin
    y = plate(x, w) do v, u
        v .* u
    end
    square = plate(x) do v
        v .* v
    end
    total = plate(x, w) do v, u
        sum(v .* u)
    end
end
@kernel product(X, b, k) = begin
    B = reshape(b, 2, k)
    y = X * B
    v = y * ones(k)
end
@kernel scales(s, M, b) = begin
    y = s .* M
    row = M ./ reshape(b, 1, :)
    outer = s .+ reshape(b, 1, :)
    curved = exp.(M) .^ s
    flat = vec(s .* M)
    whole = vec(M)
end
shifted(a, b) = a * exp(b)
@kernel helper(s, M) = y = shifted.(M, s)
@kernel covariance(x, rho) = begin
    right = reshape(x, 1, :)
    K = plate(x, right) do a, b
        exp(-(a - b)^2 / (2 * rho^2)) + ifelse(a == b, 1.0e-6, 0.0)
    end
    left = plate(x, right) do a, b
        a * a
    end
    total = sum(left)
end
@kernel tall(x, k) = y = reshape(x, :, k)
@kernel wide(x, m) = y = reshape(x, m, :)
@kernel mixed(z, v) = begin
    cost = plate(z, v) do a, b
        (a - b) * (a - b)
    end
    score = -sum(cost)
end
@kernel design(x, M, b) = begin
    D = hcat(ones(length(x)), x)
    y = D * b
    both = hcat(x, M)
    last = hcat(M, x)
    single = hcat(x)
    scaled = 2.0 .* hcat(x, x)
end
@kernel classes(g, a, b) = begin
    y = plate(g, a, b) do c, u, v
        top = max(0.0, u, v)
        ifelse(c == 2, u, ifelse(c == 3, v, 0.0)) -
            (top + log(exp(0.0 - top) + exp(u - top) + exp(v - top)))
    end
end
@kernel larger_of(a, b) = begin
    high = max.(a, b)
    either = ifelse.(a .> b, a .* b, b)
end
@kernel clipped(A, r, x, c) = begin
    low = min.(A, c)
    K = plate(r, reshape(r, 1, :)) do a, b
        a == b ? 1.0 + exp(a) : max(exp(a) / (a - b), b)
    end
    total = plate(x) do v
        sum(min.(v, c) .* sign.(v))
    end
end
@kernel typed(x) = begin
    y = scan(x; init=zero(eltype(x))) do s, v
        n = s + v
        (n, n)
    end
end
@kernel cell_loop(v) = begin
    total = begin
        acc = zero(eltype(v))
        for t in 1:length(v)
            acc += v[t]
        end
        acc
    end
end
@kernel looped(x) = begin
    y = plate(x) do v
        cell_loop(v)
    end
end

const X = [1.0 0.2; 1.0 -0.3; 1.0 0.9]
const M = [0.4 -1.2 0.7; 0.3 0.5 -0.6]
const FULL = [[0.5], [1.5, 0.25, 2.0], [0.75, 3.0]]
const OTHER = [[1.25], [0.5, 2.5, 0.8], [2.0, 0.6]]
const HOLES = [Float64[], [1.5, 0.25, 2.0], Float64[], [0.75], Float64[]]

source(spec, want; inputs...) =
    RK.flatppl_source(RK.plan(spec; have=keys(inputs), want), values(inputs))
native(spec, want; inputs...) =
    RK.prepare(RK.plan(spec; have=keys(inputs), want))(values(values(inputs))...)
# The last line calls the helpers that the lines before it define.
program(src) = last(split(src.text, "\n"))

@testset "Broadcast matrices with vectors, rows and columns" begin
    s, b = [0.5, 2.0], [0.5, 2.0, -1.0]
    scaled = source(scales, :y; s, M)
    @test scaled.text == "kernel(port1, port2) = (colstack([port1]) .* port2)"
    @test scaled.dims == (2,3)
    @test native(scales, :y; s, M) == s .* M
    @test evaluate(scaled, (; s, M)) == s .* M
    @test program(source(scales, :row; M, b)) ==
          "kernel(port1, port2) = (port1 ./ colstack(splitblocks(port2, 1)))"
    @test native(scales, :row; M, b) == M ./ permutedims(b)
    @test evaluate(source(scales, :row; M, b), (; M, b)) == M ./ permutedims(b)
    outer = source(scales, :outer; s, b)
    @test outer.dims == size(native(scales, :outer; s, b)) == (2,3)
    @test native(scales, :outer; s, b) == s .+ permutedims(b)
    @test evaluate(outer, (; s, b)) == s .+ permutedims(b)
    @test program(source(scales, :curved; s, M)) ==
          "kernel(port1, port2) = (exp.(port2) .^ colstack([port1]))"
    @test native(helper, :y; s, M) == shifted.(M, s)
    @test evaluate(source(helper, :y; s, M), (; s, M)) == shifted.(M, s)
    # The text does not depend on the sizes bound here.
    @test scaled.text == source(scales, :y; s=ones(7), M=ones(7,2)).text
    @test_throws DimensionMismatch native(scales, :y; s=ones(3), M)
    @test_throws "unequal matrix plate axes" source(scales, :y; s=ones(3), M)
end

@testset "Multiply matrices and read them in column order" begin
    b = [0.1, 0.2, -0.4, 0.8, 0.3, 0.5]
    y = source(product, :y; X, b, k=3)
    @test program(y) == "kernel(port1, port2, port3) = (port1 * colstack(splitblocks(port2, 2)))"
    @test y.dims == (3,3)
    @test native(product, :y; X, b, k=3) == X * reshape(b, 2, 3)
    @test evaluate(y, (; X, b, k=3)) == X * reshape(b, 2, 3)
    @test source(product, :v; X, b, k=3).dims == (3,)
    @test_throws "incompatible matrix dimensions" source(product, :y; X=ones(3,4), b, k=3)
    flat = source(scales, :flat; s=[0.5, 2.0], M)
    @test flat.text == "kernel_column(m, j) = m[:, j]\n" *
          "kernel_vec(m) = joinblocks(kernel_column.([m], indicesof(m[1, :])))\n" *
          "kernel(port1, port2) = kernel_vec((colstack([port1]) .* port2))"
    @test flat.dims == (6,)
    @test native(scales, :flat; s=[0.5, 2.0], M) == vec([0.5, 2.0] .* M)
    @test evaluate(flat, (; s=[0.5, 2.0], M)) == vec([0.5, 2.0] .* M)
    @test program(source(scales, :whole; M)) == "kernel(port1) = kernel_vec(port1)"
end

@testset "Put vectors and matrices side by side" begin
    x, b = [0.2, -0.3], [0.5, 1.5]
    @test source(design, :y; x, b).text == "kernel(port1, port2) = (colstack(splitblocks(" *
          "cat(ones(lengthof(port1)), port1), lengthof(ones(lengthof(port1))))) * port2)"
    @test native(design, :y; x, b) == [ones(2) x] * b
    @test evaluate(source(design, :y; x, b), (; x, b)) == [ones(2) x] * b
    for (want, expected) in (:both => [x M], :last => [M x], :single => reshape(x, 2, 1),
                             :scaled => 2 .* [x x])
        inputs = want in (:both, :last) ? (; x, M) : (; x)
        @test source(design, want; inputs...).dims == size(expected)
        @test native(design, want; inputs...) == expected
        @test evaluate(source(design, want; inputs...), inputs) == expected
    end
    @test_throws DimensionMismatch native(design, :both; x=ones(3), M)
    @test_throws "unequal hcat row counts" source(design, :both; x=ones(3), M)
end

@testset "A plate over a column and a row has both axes" begin
    x = [0.1, 0.5, 0.9]
    K = source(covariance, :K; x, rho=0.8)
    @test K.dims == (3,3)
    @test evaluate(K, (; x, rho=0.8)) ≈ native(covariance, :K; x, rho=0.8)
    @test native(covariance, :K; x, rho=0.8) ==
          [exp(-(a - b)^2 / (2 * 0.8^2)) + (a == b ? 1.0e-6 : 0.0) for a in x, b in x]
    @test K.text == source(covariance, :K; x=[0.4], rho=0.8).text
    # The cell reads only the column. Its result still has both axes.
    left = source(covariance, :left; x)
    @test left.text == "kernel_fill1(value, a1, a2) = value\n" *
          "kernel(port1) = kernel_fill1.((colstack([port1]) .* colstack([port1])), " *
          "colstack([port1]), colstack(splitblocks(port1, 1)))"
    @test left.dims == size(native(covariance, :left; x)) == (3,3)
    @test native(covariance, :total; x) ≈ 3 * sum(abs2, x)
    @test evaluate(source(covariance, :total; x), (; x)) ≈ 3 * sum(abs2, x)
    six = collect(1.0:6.0)
    @test program(source(tall, :y; x=six, k=2)) ==
          "kernel(port1, port2) = colstack(splitblocks(port1, div(lengthof(port1), port2)))"
    @test source(tall, :y; x=six, k=2).dims == (3,2)
    @test source(wide, :y; x=six, m=2).dims == (2,3)
    @test_throws DimensionMismatch native(tall, :y; x=six, k=4)
    @test_throws "incompatible reshape" source(tall, :y; x=six, k=4)
end

@testset "Pointwise operations within cells keep empty cells out of sums" begin
    r = 0.7
    y = source(power, :y; r, x=FULL)
    @test program(y) == "kernel(port1, port2) = (port1 .^ port2.values[kernel_lanes(port2.starts)])"
    @test y.dims == (6,)
    @test native(power, :y; r, x=FULL) == [r .^ v for v in FULL]
    @test evaluate(y, (; r, x=RK.flatppl_segments(FULL))) == r .^ reduce(vcat, FULL)
    total = source(power, :total; r, x=HOLES)
    @test total.dims == (5,)
    @test total.text == source(power, :total; r, x=FULL).text
    @test occursin("ifelse(data.starts[i] == 2, 0.0, data.values[i])", total.text)
    @test native(power, :total; r, x=HOLES) ≈ [sum(r .^ v; init=0.0) for v in HOLES]
    holes = RK.flatppl_segments(HOLES)
    @test evaluate(total, (; r, x=holes)) ≈ [sum(r .^ v; init=0.0) for v in HOLES]
    # The runtime's cummax can change its value when it differentiates.
    @test !occursin("cummax", total.text)
    d, z = [1.0, 2.0, -0.5], [0.1, -0.4, 0.3]
    c = source(decay, :y; dose=d, z, t=FULL)
    @test program(c) == "kernel(port1, port2, port3) = (port1[kernel_cells(port3.starts)] .* " *
          "exp.(((-exp.(port2))[kernel_cells(port3.starts)] .* " *
          "port3.values[kernel_lanes(port3.starts)])))"
    expected = [d[i] .* exp.(-exp(z[i]) .* FULL[i]) for i in 1:3]
    @test native(decay, :y; dose=d, z, t=FULL) == expected
    @test evaluate(c, (; dose=d, z, t=RK.flatppl_segments(FULL))) ≈ reduce(vcat, expected)
    # A flat result has no entry for an empty cell. The number of the
    # others does not follow from the shape of the input.
    @test_throws "cannot leave out an empty cell" source(power, :y; r, x=HOLES)
    @test_throws "column of empty cells" source(power, :total; r, x=[Float64[]])
    @test program(source(gathered, :y; x=[0.4, -0.2, 1.1], g=[[2], [1, 3, 1], [3, 2]], w=OTHER)) ==
          "kernel(port1, port2, port3) = ((port1[port2.values] ./ port3.values) .- port3.values)"
    @test source(columns, :total; x=HOLES, w=reverse.(HOLES)).dims == (5,)
    @test source(columns, :square; x=FULL).dims == (6,)
    # Two vectors of a cell need the same length. Julia would repeat a
    # single entry, which the shared entry order cannot express.
    uneven = [[0.5], [1.5, 0.25], [0.75, 3.0]]
    @test_throws DimensionMismatch native(columns, :y; x=FULL, w=uneven)
    @test_throws "unaligned ragged inputs" source(columns, :y; x=FULL, w=uneven)
    @test_throws "unaligned ragged inputs" source(columns, :y; x=FULL, w=reverse(FULL))
end

@testset "Concatenate scalars and vectors within each cell" begin
    r, z = 0.7, [0.1, -0.4, 0.3]
    lead = source(joined, :lead; r, x=FULL)
    @test lead.dims == (9,)
    expected = [[r; r .* v] for v in FULL]
    @test native(joined, :lead; r, x=FULL) == expected
    packed = RK.flatppl_segments(FULL)
    @test evaluate(lead, (; r, x=packed)) == reduce(vcat, expected)
    @test occursin("kernel(port1, port2) = cat([port1], (port1 .* ", lead.text)
    @test count("scan(", lead.text) == 2
    for x in ([[0.3]], [fill(0.5, 300), [0.1]], fill([0.2, 0.4], 301))
        @test source(joined, :lead; r, x).text == lead.text
        @test source(joined, :lead; r, x).dims == (sum(length, x) + length(x),)
    end
    every = source(joined, :every; r, z, x=FULL, w=OTHER)
    expected = [[r; z[i]; FULL[i] .* OTHER[i]; z[i] * r; OTHER[i]] for i in 1:3]
    @test native(joined, :every; r, z, x=FULL, w=OTHER) == expected
    @test evaluate(every, (; r, z, x=packed, w=RK.flatppl_segments(OTHER))) == reduce(vcat, expected)
    @test every.dims == (sum(length, expected),)
    @test source(joined, :pair; x=FULL, w=OTHER).dims == (12,)
    @test source(joined, :nested; z=abs.(z), x=FULL).dims == (15,)
    @test source(joined, :total; r, x=FULL).dims == (3,)
    @test source(joined, :width; r, x=FULL).dims == (3,)
    @test native(joined, :width; r, x=FULL) == length.(FULL) .+ 1
    @test evaluate(source(joined, :width; r, x=FULL), (; r, x=packed)) == length.(FULL) .+ 1
    @test_throws "concatenation with an empty cell" source(joined, :lead; r, x=HOLES)
end

@testset "Select, compare and initialize scalars of any cell" begin
    g, a, b = [1, 3, 2, 2], [0.2, 1.0, -0.4, 0.0], [0.6, 1.0, -0.8, 0.1]
    y = source(classes, :y; g, a, b)
    @test y.dims == (4,)
    @test occursin("ifelse.(((port1 .<= 2) .&& (2 .<= port1)), port2, ", y.text)
    @test evaluate(y, (; g, a, b)) ≈ native(classes, :y; g, a, b)
    @test native(classes, :y; g, a, b) ≈
          [(0.0, a[i], b[i])[g[i]] - log(1 + exp(a[i]) + exp(b[i])) for i in 1:4]
    # Compare both signs of zero and NaN in either position.
    hi = source(larger_of, :high; a, b)
    @test occursin("atan2(a - b, -1.0)", hi.text)
    @test evaluate(hi, (; a, b)) == max.(a, b)
    zeros_and_nan = (a=[0.0, -0.0, -0.0, NaN, 1.0], b=[-0.0, 0.0, -0.0, 1.0, NaN])
    @test isequal(evaluate(hi, zeros_and_nan), max.(zeros_and_nan.a, zeros_and_nan.b))
    @test source(larger_of, :high; a=g, b=[2, 2, 1, 4]).text ==
          "kernel(port1, port2) = max.(port1, port2)"
    @test startswith(program(source(larger_of, :either; a, b)), "kernel(port1, port2) = ifelse.(")
    start = source(typed, :y; x=a)
    @test start.text == "kernel_step1(state, item) = (state + item)\n" *
          "kernel(port1) = scan(kernel_step1, bound.kernel_c1, port1)"
    @test start.constants == ["kernel_c1" => 0.0]
    @test evaluate(start, (x=a,)) ≈ cumsum(a)
    # Unrolling the loop would put a cell's length into the text.
    @test native(looped, :y; x=FULL) ≈ sum.(FULL)
    @test_throws "a for loop. Write a recurrence as a scan" source(looped, :y; x=FULL)
end

@testset "Guards, minima and signs apply to each entry" begin
    low = source(clipped, :low; A=M, c=0.2)
    @test low.dims == (2, 3)
    @test native(clipped, :low; A=M, c=0.2) == min.(M, 0.2)
    @test evaluate(low, (; A=M, c=0.2)) == min.(M, 0.2)
    # The diagonal divides by zero unless the guard protects it.
    r = [0.5, -1.0, 2.0]
    K = source(clipped, :K; r)
    @test K.dims == (3, 3)
    @test K.text == source(clipped, :K; r=ones(5)).text
    @test evaluate(K, (; r)) ≈ native(clipped, :K; r)
    @test native(clipped, :K; r) ≈
          [a == b ? 1 + exp(a) : max(exp(a) / (a - b), b) for a in r, b in r]
    @test source(clipped, :total; x=HOLES, c=0.9).dims == (5,)
    @test native(clipped, :total; x=HOLES, c=0.9) ≈ [sum(min.(v, 0.9)) for v in HOLES]
    total = source(clipped, :total; x=HOLES, c=0.9)
    @test evaluate(total, (x=RK.flatppl_segments(HOLES), c=0.9)) ≈ [sum(min.(v, 0.9)) for v in HOLES]
end

end


module FlatPPLDensityTermTests
# The calls in the terms of a log density: derivative rules, special
# functions, checks that throw, method selection by a constant and tuples.

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
import LinearAlgebra
import LogExpFunctions
import SpecialFunctions
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
using ReactiveKernels: @kernel, @traceable, plate, scan, scalar_derivative_rule

emit = RK.flatppl_source
native(k, d; want=RK._KERNEL_DEFAULT_BOUNDARY) = RK.prepare(k; want)(d...)

using ..FlatPPLValues: evaluate, target

@kernel lgamma_graph(x::Float64) = begin
    y::Float64 = SpecialFunctions.loggamma(x)
    dy::Float64 = SpecialFunctions.digamma(x)
    return y, dy
end
const lgamma = scalar_derivative_rule(lgamma_graph; primal=:y, partials=(x=:dy,), name=:lgamma)
@kernel lbeta_graph(a::Float64, b::Float64) = begin
    y::Float64 = SpecialFunctions.logbeta(a, b)
    da::Float64 = SpecialFunctions.digamma(a) - SpecialFunctions.digamma(a + b)
    db::Float64 = SpecialFunctions.digamma(b) - SpecialFunctions.digamma(a + b)
    return y, da, db
end
const lbeta = scalar_derivative_rule(lbeta_graph; primal=:y, partials=(a=:da, b=:db), name=:lbeta)

@kernel gamma_terms(x::Vector{Float64}, shape::Float64, rate::Float64) = begin
    y = plate(x) do v
        v > 0 && shape > 0 ? shape * log(rate) - lgamma(shape) + (shape - 1) * log(v) - rate * v : -Inf
    end
    total::Float64 = sum(y)
end
@kernel beta_term(x::Float64, a::Float64, b::Float64) =
    y = 0 < x < 1 ? (a - 1) * log(x) + (b - 1) * log1p(-x) - lbeta(a, b) : -Inf
@kernel log_normal(x::Vector{Float64}) = begin
    y = plate(x) do a
        a < floatmin(Float64) ? a : log(a)
    end
end
@kernel lower_limit(x::Float64) = y = x + floatmin(typeof(x))
@kernel default_limits(x::Float64) = y = x < floatmin() ? floatmax() : floatmin(x)
@kernel single_limit(x::Float64) = y = x + floatmin(Float32)
@kernel cauchy_term(z::Float64) = y = -log(π) - log1p(z^2) + log(2) - z / π
@kernel softplus_terms(x::Vector{Float64}, seen::AbstractVector{Bool}) = begin
    y = plate(x, seen) do v, s
        -RK.rk_log1pexp(ifelse(s, -v, v))
    end
end
@kernel rising(a::Vector{Float64}, m::Vector{Int}) = begin
    y = plate(a, m) do s, k
        s > 0 ? RK._rk_logrising(s, k) : -Inf
    end
end

@testset "A derivative rule translates as the calculation it differentiates" begin
    d = (x=[0.3, -1.0, 2.0], shape=2.5, rate=0.7)
    y = emit(gamma_terms, d; want=:y)
    @test evaluate(y, d) ≈ native(gamma_terms, d; want=:y)
    @test evaluate(y, (; d..., shape=-1.0)) == fill(-Inf, 3)
    @test occursin("loggamma(ifelse(", y.text) && !occursin("digamma", y.text)
    @test y.text == emit(gamma_terms, (; d..., x=ones(500)); want=:y).text
    # Both forms of log beta, on either side of the change at 10.
    for (a, b) in ((2.0, 0.5), (0.5, 40.0), (40.0, 0.5), (12.0, 12.0), (1e3, 2e8))
        t = (; x=0.4, a, b)
        density = target(emit(beta_term, t))
        @test density(t) ≈ native(beta_term, t) rtol=1e-13
        @test density((; t..., x=1.5)) == -Inf
    end
    # Julia throws for a negative shape. Like log, the target answers NaN.
    t = (; x=0.4, a=-0.5, b=2.0)
    @test isnan(evaluate(emit(beta_term, t), t))
    @test_throws DomainError native(beta_term, t)
    @test evaluate(emit(cauchy_term, (; z=0.7)), (; z=0.7)) ≈ native(cauchy_term, (; z=0.7))
    s = (x=[-800.0, -40.0, 0.0, 0.5, 40.0, 800.0], seen=[true, false, true, false, true, false])
    y = emit(softplus_terms, s; want=:y)
    @test evaluate(y, s) ≈ native(softplus_terms, s; want=:y)
    @test y.text == emit(softplus_terms, (; s..., seen=BitVector(s.seen)); want=:y).text
end

@testset "Floating-point limits do not depend on the input value" begin
    lo = floatmin(Float64)
    d = (; x=[-1.0, 0.0, prevfloat(lo), lo, nextfloat(lo), 0.5])
    src = emit(log_normal, d)
    @test last.(src.constants) == [lo]
    @test evaluate(src, d) == native(log_normal, d)
    @test src.text == emit(log_normal, (; x=ones(500))).text
    for k in (lower_limit, default_limits, single_limit)
        f = target(emit(k, (; x=1.0)))
        for x in (0.0, lo)
            @test f((; x)) == native(k, (; x))
        end
    end
end

@testset "Linked beta shapes on both sides of the smallest normal number" begin
    for (k, obs) in ((Laws.beta.logpdf, (; x=0.4)),
                     (Laws.beta_binomial.logpdf, (; observed=2, n=5)))
        d = (; obs..., logit_mu=0.0, precision=2.0)
        have = keys(d)
        src = emit(k, d; have, want=:logpdf)
        f = target(src)
        ref = RK.prepare(k; have, want=:logpdf)
        for logit_mu in (-800.0, -720.0, -1.5, 0.0, 720.0, 800.0)
            e = (; d..., logit_mu)
            @test isfinite(f(e))
            @test f(e) ≈ ref(e...) rtol=1e-12
        end
    end
end

@testset "A count can select each form of a rule" begin
    d = (a=[0.5, 3.2, 1e12, 700.0, 2.0, -1.0, 4.0], m=[3, 40, 12, 5000, 0, 2, 20])
    src = emit(rising, d; want=:y)
    @test evaluate(src, d) ≈ native(rising, d; want=:y) rtol=1e-13
    @test src.text == emit(rising, (a=ones(300), m=ones(Int, 300)); want=:y).text
end

@traceable whole(x::Integer) = true
@traceable whole(x::Real) = isfinite(x) && x == floor(x)
@traceable function checked(n::Integer)
    n >= 0 || throw(DomainError(n, "negative"))
    return Int(n)
end
@kernel counts(k::Vector{Int}, x::Vector{Float64}, a::Float64) = begin
    y = plate(k, x) do i, v
        (whole(i) && whole(v) ? float(i) * a - i : a - float(i)) + (i - a)
    end
end
@kernel trials(n::Int, a::Float64) = y = checked(n) * a
@traceable root(n) = n < 0 ? throw(DomainError(n, "negative")) : sqrt(n)
@kernel roots(n::Int, a::Float64) = y = a > 0 ? a * root(n) : a
@kernel each_trial(n::Vector{Int}, a::Float64) = y = plate(n) do i
    i == 7 ? 0.0 : checked(i) * a
end
@traceable function needs_positive(a)
    a > 0 || throw(DomainError(a, "not positive"))
    return log(a)
end
@kernel unknown_check(a::Float64) = y = needs_positive(a)
# Lowered code picks the message before the throw.
@traceable function in_range(x, strict)
    if strict ? x <= 0 : x < 0
        throw(DomainError(x, strict ? "must be positive" : "must not be negative"))
    end
    1.0 * x
end
@kernel ranged(n::Int, strict::Bool, a::Float64) = y = in_range(n, strict) * a
@kernel ranged_real(strict::Bool, a::Float64) = y = in_range(a, strict)

@testset "Counts convert to reals and a check that throws is settled" begin
    d = (k=[0, 3, 2], x=[1.0, 0.5, Inf], a=0.3)
    @test evaluate(emit(counts, d; want=:y), d) ≈ native(counts, d; want=:y)
    @test evaluate(emit(trials, (n=5, a=0.3)), (n=5, a=0.3)) == 1.5
    @test_throws "a check fails for these inputs" emit(trials, (n=-1, a=0.3))
    @test_throws DomainError native(trials, (n=-1, a=0.3))
    @test evaluate(emit(roots, (n=9, a=0.3)), (n=9, a=0.3)) ≈ native(roots, (n=9, a=0.3)) ≈ 0.9
    # Only a real decides whether the arm that fails would run.
    @test_throws "FlatPPL has no exceptions" emit(roots, (n=-9, a=0.3))
    @test emit(each_trial, (n=[1, 2], a=0.3); want=:y).dims == (2,)
    @test_throws "a check fails for these inputs" emit(each_trial, (n=[1, -2], a=0.3); want=:y)
    # The target cannot throw, so a check on a real has no translation.
    @test_throws "FlatPPL has no exceptions" emit(unknown_check, (; a=0.3))
    d = (n=0, strict=false, a=0.3)
    @test evaluate(emit(ranged, d), d) == native(ranged, d) == 0.0
    @test_throws "a check fails for these inputs" emit(ranged, (n=0, strict=true, a=0.3))
    @test_throws DomainError native(ranged, (n=0, strict=true, a=0.3))
    @test_throws "FlatPPL has no exceptions" emit(ranged_real, (strict=true, a=0.3))
end

@kernel each_real(x::Vector{Float64}) = y = plate(x) do v
    needs_positive(v)
end
@kernel both_checked(x::Float64, m::Matrix{Float64}) = y = needs_positive(x) * sum(m)

@testset "The caller fixes a real input or states that it is never negative" begin
    fix(k, d; kw...) = RK.flatppl_source(k, d; want=:y, kw...)
    d = (; a=0.3)
    @test evaluate(fix(unknown_check, d; fixed=(:a,)), d) ≈ native(unknown_check, d)
    @test_throws "a check fails for these inputs" fix(unknown_check, (; a=-0.3); fixed=(:a,))
    d = (; x=[0.3, 2.0])
    @test_throws "FlatPPL has no exceptions" fix(each_real, d)
    @test evaluate(fix(each_real, d; fixed=(:x,)), d) ≈ native(each_real, d)
    @test_throws "a check fails for these inputs" fix(each_real, (; x=[0.3, -2.0]); fixed=(:x,))
    # Zero is not negative, so this alone does not settle `a > 0`.
    @test_throws "FlatPPL has no exceptions" fix(unknown_check, (; a=0.3); nonnegative=(:a,))
    @test_throws "never negative" fix(unknown_check, (; a=-0.3); nonnegative=(:a,))
    @test_throws "b is not an input" fix(unknown_check, (; a=0.3); fixed=(:b,))
    @test_throws "b is not an input" fix(unknown_check, (; a=0.3); nonnegative=(:b,))
    d = (x=0.3, m=ones(2, 2))
    @test_throws "m is not a real number or vector" fix(both_checked, d; fixed=(:x, :m))
    @test evaluate(fix(both_checked, d; fixed=(:x,)), d) ≈ native(both_checked, d)
    # Integers and flags are fixed already.
    @test evaluate(fix(ranged, (n=2, strict=true, a=0.3); fixed=(:n, :strict)), (n=2, strict=true, a=0.3)) ≈ 0.6
end

@traceable pick(::Val{:exp}, x) = exp.(x)
@traceable pick(::Val{:twice}, x) = 2.0 .* x
@traceable power(::Val{K}, x) where {K} = K * x
@kernel by_type(x::Vector{Float64}) = y = pick(Val{:exp}(), x)
@kernel by_value(x::Vector{Float64}) = y = pick(Val(:twice), x)
@kernel in_cell(x::Vector{Float64}) = y = plate(x) do v
    v > 0 ? power(Val(3), v) : 0.0
end
@kernel by_input(x::Vector{Float64}, kind) = y = pick(kind, x)

@testset "A constant selects the method" begin
    x = [0.5, 0.2]
    @test emit(by_type, (; x)).text == "kernel(port1) = exp.(port1)"
    @test evaluate(emit(by_value, (; x)), (; x)) == 2x
    @test evaluate(emit(in_cell, (; x=[0.5, -0.2]); want=:y), (; x=[0.5, -0.2])) == [1.5, 0.0]
    src = emit(by_input, (; x, kind=Val(:exp)))
    @test src.inputs == [:x]
    @test src.text == emit(by_type, (; x)).text
    @test_throws "no source for pick" emit(by_input, (; x, kind=Val(:none)))
end

module FirstScope end
module SecondScope end
struct Scope{Owner,Flag} end
@traceable apply_in(::Scope{FirstScope,false}, x) = exp.(x)
@traceable apply_in(::Scope{SecondScope,false}, x) = 2.0 .* x
@traceable scoped_read(x, i) = apply_in(Scope{FirstScope,false}(), x[i])
@kernel selected(x::Vector{Float64}, i::Vector{Int}) = y = scoped_read(x, i)
@kernel other_scope(x::Vector{Float64}, i::Vector{Int}) = y = apply_in(Scope{SecondScope,false}(), x[i])

@testset "A module in a singleton selects the helper at translation time" begin
    small = (x=[0.1, -0.5], i=[2, 1, 2])
    large = (x=[-0.8, 0.4, 0.5, 0.7], i=[3, 1, 2, 4, 1])
    for k in (selected, other_scope)
        src = emit(k, small)
        @test src.inputs == [:x, :i]
        @test src.text == emit(k, large).text
        for d in (small, large)
            @test evaluate(src, d) ≈ native(k, d)
        end
    end
    # A source provider may splice the module directly or quote it. A local
    # with the same spelling shadows only the name, never the module object.
    F = ReactiveKernelsFlatPPL._FlatPPL
    env = Dict(:FirstScope => 1)
    for owner in (FirstScope, QuoteNode(FirstScope))
        call = Expr(:call, Expr(:curly, :Scope, owner, false))
        @test F.singleton_call(call, env, @__MODULE__, (;)).value === Scope{FirstScope,false}()
    end
    @test F.singleton_call(:(Scope{FirstScope,false}()), env, @__MODULE__, (;)) === nothing
end

@kernel over_tuple(a::Float64, b::Float64, m::Vector{Float64}) = begin
    t = (a, b)
    p = plate(t, m) do v, c
        (v - c)^2
    end
    out::Float64 = sum(p)
    return out
end
@kernel over_counts(x::Vector{Float64}) = begin
    y = plate((1, 3)) do i
        x[i]
    end
end
@kernel over_mixed(a::Float64) = begin
    y = plate((1, a)) do v
        2.0 * v
    end
end

@testset "A plate over a tuple has one cell per entry" begin
    d = (a=0.5, b=0.2, m=[0.0, 1.0])
    src = emit(over_tuple, d)
    @test occursin("[port1, port2]", src.text)
    @test evaluate(src, d) ≈ native(over_tuple, d) ≈ 0.89
    @test_throws "unequal vector lengths" emit(over_tuple, (; d..., m=[0.0, 1.0, 2.0]))
    x = [0.1, 0.2, 0.3]
    @test evaluate(emit(over_counts, (; x); want=:y), (; x)) == x[[1, 3]]
    @test_throws "vector of real scalars" emit(over_mixed, (; a=0.5); want=:y)
end

@traceable function settled(x)
    y = zero(x)
    s = (x, 1.0)
    if x == Inf
        y = x
    else
        t = x^2
        if t < 4
            y = log1p(t)
        else
            u, v = s
            y = log(u) + v
        end
    end
    return y
end
@kernel statements(x::Vector{Float64}) = begin
    y = plate(x) do v
        v > 0 ? settled(v) : -Inf
    end
end

@traceable function early(x, s)
    s > 0 || return zero(s)
    u = 2.0 .* x .- s
    return sum(u)
end
@kernel returns(x::Vector{Float64}, s::Float64) = y = early(x, s)

@testset "Both arms of an if statement assign a local" begin
    d = (; x=[0.5, 3.0, -2.0, Inf])
    src = emit(statements, d; want=:y)
    @test evaluate(src, d) ≈ native(statements, d; want=:y)
    # An early return leaves the rest of the body to the other arm.
    src = emit(returns, (x=[0.5, 3.0], s=0.7))
    for s in (0.7, -1.0)
        @test evaluate(src, (; x=[0.5, 3.0], s)) ≈ native(returns, (; x=[0.5, 3.0], s))
    end
end

# A type on a local holds for every assignment to that name in its scope.
@kernel typed_arm(x::Float64) = y = begin
    if x > 0
        z::Float64 = 2x
        -z - exp(-z)
    else
        -Inf
    end
end
@kernel untyped_arm(x::Float64) = y = begin
    if x > 0
        z = 2x
        -z - exp(-z)
    else
        -Inf
    end
end
@kernel typed_cells(x::Vector{Float64}) = y = plate(x) do v
    if v > 0
        z::Float64 = 2v
        -z - exp(-z)
    else
        -Inf
    end
end
@kernel typed_again(x::Float64) = y = begin
    if x > 0
        z::Float64 = 2x
        z = z + 1.0
        z * x
    else
        0.0
    end
end
@kernel typed_vector(x::Vector{Float64}, s::Float64) = y = begin
    if s > 0
        z::Vector{Float64} = x .* s
        sum(z)
    else
        0.0
    end
end
@kernel typed_pair(x::Float64) = y = begin
    if x > 0
        (a::Float64, b) = (2x, 3x)
        a * b
    else
        0.0
    end
end
# Julia converts the integer to a real, in the other arm too.
@kernel typed_count(x::Float64, n::Int) = y = begin
    if x > 0
        z::Float64 = n
        x / z
    else
        0.0
    end
end
@kernel typed_counts(n::Vector{Int}, s::Float64) = y = begin
    if s > 0
        z::Vector{Float64} = n
        sum(z .* s)
    else
        0.0
    end
end
@kernel typed_other(x::Float64, n::Int) = y = begin
    if x > 0
        z::Float64 = 2x
    else
        z = n
    end
    z isa Float64 ? z / 2 : -1.0
end
@kernel typed_narrow(x::Float64) = y = begin
    if x > 0
        z::Float32 = 2x
        x * z
    else
        0.0
    end
end

@testset "A local can have a declared type" begin
    @test emit(typed_arm, (; x=1.5)).text == emit(untyped_arm, (; x=1.5)).text
    xs = [1.5, 0.25, -2.0]
    for k in (typed_arm, typed_again, typed_pair)
        src = emit(k, (; x=1.5))
        for x in xs
            @test evaluate(src, (; x)) ≈ native(k, (; x))
        end
    end
    @test evaluate(emit(typed_cells, (; x=xs); want=:y), (; x=xs)) ≈ native(typed_cells, (; x=xs); want=:y)
    for k in (typed_count, typed_other)
        src = emit(k, (x=1.5, n=3))
        for x in xs
            @test evaluate(src, (; x, n=3)) ≈ native(k, (; x, n=3))
        end
    end
    src = emit(typed_vector, (x=xs, s=0.5))
    for s in (0.5, -1.0)
        @test evaluate(src, (; x=xs, s)) ≈ native(typed_vector, (; x=xs, s))
    end
    src = emit(typed_counts, (n=[2, 0, 5], s=0.5))
    for s in (0.5, -1.0)
        @test evaluate(src, (; n=[2, 0, 5], s)) ≈ native(typed_counts, (; n=[2, 0, 5], s))
    end
    # FlatPPL has no conversion that would change the value.
    @test_throws "local conversion of" emit(typed_narrow, (; x=1.5))
end

@testset "The endpoints of the Gumbel law translate" begin
    gumbel = Laws.gumbel
    for want in (:logpdf, :logcdf, :cdf)
        k = getproperty(gumbel, want)
        have = (:location, :scale, :x)
        d = (location=0.2, scale=0.7, x=1.1)
        src = emit(k, d; have, want)
        for x in (1.1, -0.4), scale in (0.7, 2.0)
            e = (; location=0.2, scale, x)
            @test evaluate(src, e) ≈ RK.prepare(k; have, want)(e...)
        end
    end
end

@kernel arm_sum(x::Vector{Float64}, s::Float64) = y = all(x .> 0) && s > 0 ? sum(s .* log.(x)) : -Inf
@kernel either(x::Vector{Float64}, s::Float64) = y = s > 0 ? log.(x) : x
@kernel one_shape(x::Vector{Float64}, s::Float64) = y = s > 0 ? log.(x) : 0.0
@kernel per_cell(x::Vector{Float64}, w::Vector{Float64}) = y = plate(x) do v
    v > 0 ? v * sum(log.(w)) : 0.0
end
@kernel compared(x::Vector{Float64}, s::Float64) = y = s > 0 ? (x == x ? s : 1.0) : 0.0
@kernel normalized(x::Vector{Float64}) = y = x .- LogExpFunctions.logsumexp(x)

@testset "An arm reads whole vectors only on their own axis" begin
    d = (x=[0.5, 2.0, 3.0], s=0.7)
    src = emit(arm_sum, d)
    # The log of an entry that the guard excludes is protected.
    for e in (d, (; d..., s=-1.0), (; d..., x=[0.5, -2.0, 0.0]))
        @test evaluate(src, e) ≈ native(arm_sum, e)
    end
    @test src.text == emit(arm_sum, (; d..., x=ones(400))).text
    selected = target(emit(either, d))
    for e in (d, (; d..., s=-1.0))
        @test selected(e) ≈ native(either, e)
    end
    # The target would repeat the scalar arm along the vector.
    @test_throws "arms with different shapes" emit(one_shape, d)
    # Three cells and three entries: a condition per cell cannot select entries.
    @test_throws "broadcast in a cell" emit(per_cell, (x=[1.0, -2.0, 3.0], w=d.x); want=:y)
    @test_throws "non-scalar operand of ==" emit(compared, d)
    @test evaluate(emit(normalized, (; d.x)), (; d.x)) ≈ native(normalized, (; d.x))
end

# A log CDF as DistributionKernels writes it: each operation of the rule
# selects a tail, so an arm of the caller reads a branch inside the rule.
RK.@_record_source scaled_tail(z, w) = z < 0 ? SpecialFunctions.erfcx(w) : 0.0
RK.@_record_source from_tail(z, w, scaled) =
    z < 0 ? log(scaled) - w^2 - log(2.0) : log1p(-0.5 * SpecialFunctions.erfc(-w))
@kernel logcdf_graph(z::Float64) = begin
    w = -z / sqrt(2.0)
    scaled = scaled_tail(z, w)
    y::Float64 = from_tail(z, w, scaled)
    slope::Float64 = z < 0 ? sqrt(2 / π) / scaled : exp(-0.5 * z^2 - 0.5 * log(2π) - y)
    return y, slope
end
const logcdf = scalar_derivative_rule(logcdf_graph; primal=:y, partials=(z=:slope,), name=:logcdf)
@kernel censored(y::Vector{Float64}, mu::Float64, low::Float64) = begin
    p = plate(y) do v
        v <= low ? logcdf(low - mu) : -0.5 * (v - mu)^2
    end
    total::Float64 = sum(p)
end
@kernel error_functions(x::Vector{Float64}) = y = SpecialFunctions.erf.(x) .+ SpecialFunctions.erfc.(x) .*
    SpecialFunctions.erfcx.(x) .+ SpecialFunctions.logerfc.(x)

@testset "An arm calls a derivative rule that selects a tail" begin
    d = (y=[0.5, -1.0, -3.0], mu=0.2, low=-0.5)
    src = emit(censored, d; want=:total)
    # A standard module holds the error functions. The text binds it once.
    @test count("standard_module(", src.text) == 1
    for mu in (0.2, -4.0, 40.0)
        e = (; d..., mu)
        @test evaluate(src, e) ≈ native(censored, e; want=:total)
    end
    @test src.text == emit(censored, (; d..., y=ones(300)); want=:total).text
    x = [-30.0, -1.0, 0.0, 0.5, 5.0, 30.0]
    @test evaluate(emit(error_functions, (; x=x[2:end])), (; x=x[2:end])) ≈ native(error_functions, (; x=x[2:end]))
end

# A package's own translation, which it declares valid where RK passes 1.
root_of(x) = sqrt(x)
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(root_of), args)
    x = only(args)
    ReactiveKernelsFlatPPL._FlatPPL.Term("sqrt$(x.n === nothing ? "" : ".")($x)", Float64, x.n, nothing, x.mapped)
end
ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(root_of)) = true
@kernel rooted(x::Vector{Float64}, s::Float64) = y = plate(x) do v
    v > 0 ? s * root_of(v) : v
end
@kernel shares(v::Vector{Float64}, k::Vector{Int}) = y = plate(k) do i
    i > 0 ? v[i] - LogExpFunctions.logsumexp(v) : -Inf
end
@kernel one_share(v::Vector{Float64}, s::Float64) = y = s > 0 ? LogExpFunctions.logsumexp(v) : s
@kernel added(x::Vector{Float64}, w::Vector{Float64}) = y = plate(x, w) do u, v
    u >= 0 ? LogExpFunctions.logaddexp(log(u), v) : v
end
@traceable function scaled_pair(k, a)
    p, q = promote(k, a)
    p * q - q
end
@kernel promoted(k::Int, a::Float64) = y = a > 0 ? scaled_pair(k, a) : 0.0
@kernel opposite(x::Vector{Float64}, k::Int) = y = x[1] > 0 ? x[4 + -k] * -k : sum(x) * -k
@kernel promoted_counts(k::Int, n::Int, a::Float64) = y = a > 0 ? a * scaled_pair(k, n) : 0.0

@testset "An arm calls a function that a package translates" begin
    d = (x=[4.0, -1.0, 0.0], s=0.5)
    src = emit(rooted, d; want=:y)
    # The root of a negative number throws in Julia, so the evaluation shows
    # that the arm which is not selected reads 1.
    @test evaluate(src, d) == native(rooted, d; want=:y) == [1.0, -1.0, 0.0]
    @test occursin("sqrt.(ifelse.(", src.text)
    @test src.text == emit(rooted, (; d..., x=ones(300)); want=:y).text
    # The cells share the vector, so one condition covers all of them.
    d = (v=[0.1, -0.4, 2.0], k=[3, 0, 1])
    src = emit(shares, d; want=:y)
    @test occursin("logsumexp(ifelse.(lany(", src.text)
    for k in (d.k, [0, 0, 0])
        @test evaluate(src, (; d..., k)) ≈ native(shares, (; d..., k); want=:y)
    end
    src = emit(one_share, (; d.v, s=1.0))
    for s in (1.0, -1.0)
        @test evaluate(src, (; d.v, s)) ≈ native(one_share, (; d.v, s))
    end
end

@testset "The negative of an integer" begin
    for x in ([1.0, 2.0, 3.0], [-1.0, 2.0, 3.0])
        d = (; x, k=2)
        @test evaluate(emit(opposite, d), d) == native(opposite, d) == (x[1] > 0 ? -4.0 : -8.0)
    end
    @test_throws "not proven inside 1:3" emit(opposite, (x=[1.0, 2.0, 3.0], k=4))
end

@testset "An arm adds two exponentials and promotes two numbers" begin
    d = (x=[0.5, -1.0, 0.0, 0.0, 1e-300, Inf], w=[0.3, 0.2, -Inf, 1.5, 700.0, Inf])
    src = emit(added, d; want=:y)
    @test isequal(evaluate(src, d), native(added, d; want=:y))
    @test src.text == emit(added, (x=ones(300), w=ones(300)); want=:y).text
    for a in (0.5, -1.0)
        @test evaluate(emit(promoted, (; k=3, a)), (; k=3, a)) == native(promoted, (; k=3, a))
        e = (; k=3, n=4, a)
        @test evaluate(emit(promoted_counts, e), e) == native(promoted_counts, e)
    end
end

halves(s, n) = fill(0.5 * s, n)
@traceable gate(s, n, on) = on ? fill(s, n) : fill(2.0, n)
@kernel filled(s::Float64, y::Vector{Float64}, n::Int, k::Int) =
    out = sum(fill(s, length(y)) .* y .+ halves(s, n)) + sum(gate(s, n, k > 1) .* y) + s * sum(fill(k, n) .* y)
@kernel filled_cells(s::Float64, y::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    out = plate(rows) do r
        sum(fill(s, length(r)) .* y[r])
    end
end

# An inner plate and a scan read the whole vectors of their cell.
@kernel cell_series(s::Float64, y::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    out = plate(rows) do r
        v = fill(s, length(r)) .* y[r]
        first_entry = plate(1:1) do k
            v[k] * s
        end
        tail = scan(2:length(r); init=0.0) do c, i
            z = c * 0.5 + v[i] - v[i - 1]
            return z, z
        end
        sum(first_entry) + sum(tail)
    end
end

@testset "A vector of one repeated scalar takes its length from the inputs" begin
    d = (s=0.7, y=[0.5, -1.0, 2.0], n=3, k=2)
    src = emit(filled, d)
    @test occursin("fill(port1, lengthof(port2))", src.text)
    for e in (d, (; d..., k=1))
        @test evaluate(emit(filled, e), e) ≈ native(filled, e)
    end
    @test src.text == emit(filled, (; d..., y=ones(40), n=40)).text
    @test_throws "fill requires one positive length" emit(filled, (; d..., n=0))
    # Cells of different lengths fill one vector over all their entries.
    c = (s=0.7, y=d.y, rows=[[1, 3], [2], [3, 3, 1]])
    cells = emit(filled_cells, c)
    @test cells.dims == (3,)
    @test cells.text == emit(filled_cells, (; c..., rows=[[1], [2, 3]])).text
    @test native(filled_cells, c) ≈ 0.7 .* [2.5, -1.0, 4.5]
    @test evaluate(cells, (; c..., rows=RK.flatppl_segments(c.rows))) ≈ 0.7 .* [2.5, -1.0, 4.5]
    e = (s=0.7, y=d.y, rows=[[1, 2, 3], [3, 1, 2]])
    series = emit(cell_series, e)
    @test series.dims == (2,)
    @test evaluate(series, (; e..., rows=RK.flatppl_segments(e.rows))) ≈ native(cell_series, e)
    @test series.text == emit(cell_series, (; e..., rows=[[1, 2], [2, 3], [3, 1]])).text
end

@kernel transposed(a::Matrix{Float64}, b::Matrix{Float64}) =
    out = sum(a * transpose(b)) + sum(adjoint(b) * a) + sum(permutedims(a) * b)
@kernel complement(m::Matrix{Float64}, k::Vector{Int}) = out = (1 .- m) .* k
@kernel over_rows(m::Matrix{Float64}) = out = plate(eachrow(m)) do r
    sum(abs2, r) + r[1]
end
@kernel over_columns(m::Matrix{Float64}) = out = plate(eachcol(m)) do c
    c isa Vector ? 0.0 : c[2]
end
@kernel kernel_matrix(x::Vector{Float64}) = begin
    i = collect(eachindex(x))
    out = plate(x, reshape(x, 1, :), i, reshape(i, 1, :)) do a, b, j, k
        exp(-(a - b)^2) + ifelse(j == k, 0.1, 0.0)
    end
end
@kernel gathered(w::Matrix{Float64}, i::Vector{Int}) = out = w[1, vec(reshape(i, 1, :))]
@kernel picked(x, idx) = sum(x[vec(idx)])
@kernel ordered(x, idx::Matrix{Int}) = y = x[vec(idx)]
@kernel guarded_positions(x, idx) = y = plate(vec(idx)) do i
    i > 0 ? x[i] : 0.0
end
@kernel pairs_at(left, right, row, col) = y = plate(left, right, row, col) do a, b, i, j
    exp(-(a - b)^2) + ifelse(i == j, 0.1, 0.0)
end
@kernel row_products(v::Vector{Float64}, m::Matrix{Float64}) = begin
    i = collect(eachindex(v))
    k = ifelse.(i .== transpose(i), 2.0, 0.3) .* m
    out = transpose(v) * v + sum(transpose(v) * k) + (transpose(v) * k) * v + sum(permutedims(v) * v)
end

@testset "Integer matrix inputs keep their axes and column order" begin
    x = [1.0, 2.0, 3.0]
    d = (; x, idx=[1 2; 3 1])
    @test evaluate(emit(picked, d), d) == native(picked, d) == 7.0
    src = emit(ordered, d)
    @test src.dims == (4,)
    @test emit(ordered, d; fixed=(:idx,)).text == src.text
    @test evaluate(src, d) == native(ordered, d) == [1.0, 3.0, 2.0, 1.0]
    other = (; x, idx=repeat([2 1 3], 12, 1))
    @test emit(ordered, other).text == src.text
    @test evaluate(src, other) == native(ordered, other)
    @test_throws "empty input" emit(ordered, (; x, idx=zeros(Int, 2, 0)))
    @test_throws "index outside" emit(ordered, (; x, idx=[1 2; 4 1]))

    # Extrema alone cannot prove that the zero positions are never read.
    masked = (; x, idx=[0 2; 3 0])
    @test evaluate(emit(guarded_positions, masked), masked) == native(guarded_positions, masked)
    @test_throws "not proven inside" emit(guarded_positions, (; x, idx=[0 2; 4 0]))

    # A data split can make both the locations and their indices inputs.
    inputs(v) = (; left=v, right=reshape(v, 1, :), row=collect(eachindex(v)),
                   col=reshape(collect(eachindex(v)), 1, :))
    grid = inputs(x)
    paired = emit(pairs_at, grid)
    @test paired.dims == (3, 3)
    @test evaluate(paired, grid) ≈ native(pairs_at, grid) ≈ native(kernel_matrix, (; x))
    changed = (; grid..., col=[3 1 1])
    @test evaluate(paired, changed) ≈ native(pairs_at, changed)
    @test paired.text == emit(pairs_at, inputs(ones(12))).text
end

@testset "Matrices transpose, mix with integers and iterate by row" begin
    a, b = [0.1 0.2 -0.7; 0.3 0.4 1.1], [1.0 -0.5 0.2; 0.7 0.1 -1.3]
    @test evaluate(emit(transposed, (; a, b)), (; a, b)) ≈ native(transposed, (; a, b))
    d = (m=a, k=[2, -3])
    src = emit(complement, d)
    @test src.dims == (2, 3)
    @test evaluate(src, d) ≈ native(complement, d)
    for (k, n) in ((over_rows, 2), (over_columns, 3))
        src = emit(k, (; m=a))
        @test src.dims == (n,)
        @test evaluate(src, (; m=a)) ≈ native(k, (; m=a))
        @test src.text == emit(k, (; m=ones(30, 20))).text
    end
    x = [0.1, 0.5, 0.9]
    src = emit(kernel_matrix, (; x))
    @test src.dims == (3, 3)
    @test evaluate(src, (; x)) ≈ native(kernel_matrix, (; x))
    @test src.text == emit(kernel_matrix, (; x=ones(50))).text
    @test evaluate(emit(gathered, (w=a, i=[3, 1])), (w=a, i=[3, 1])) == [-0.7, 0.1]
    @test_throws "outside" emit(gathered, (w=a, i=[3, 4]))
    # transpose(v) * v is a scalar and permutedims(v) * v a vector of one entry.
    d = (v=[0.5, -1.0], m=[1.0 2.0; 3.0 4.0])
    src = emit(row_products, d)
    @test evaluate(src, d) ≈ native(row_products, d)
    @test src.text == emit(row_products, (v=ones(9), m=ones(9, 9))).text
end

@traceable seeded(a, r) = a isa Number && r isa AbstractMatrix ? throw(ArgumentError("one seed per column")) :
    typeof(a) <: Number && typeof(r) <: AbstractVector ? a .* r : r .- sum(a)
@kernel by_type(a::Float64, r::Vector{Float64}) = out = sum(seeded(a, r)) + sum(seeded(r, r))
@kernel wrong_type(a::Float64, r::Matrix{Float64}) = out = sum(seeded(a, r))
@traceable function regrouped(x, z, rate)
    pair = (z, x, rate)
    a, b, r = pair
    return a .* r .+ b .* z[1]
end
@kernel tupled(x::Vector{Float64}, z::Vector{Float64}, rate::Float64) = out = regrouped(x, z, rate)
# Its bound has the type of the argument: x < oftype(float(x), loghalf).
const log1mexp = ReactiveKernelsFlatPPL._FlatPPL.LogExpFunctions.log1mexp
@kernel typed_bound(x::Float64) = out = log1mexp(x)
@traceable function nested_uses(x, s)
    a = exp.(-s .* x) .+ x
    b = a .* a .+ sqrt.(a .* a .+ 1.0)
    c = b ./ (b .+ 1.0) .+ b
    d = c .* c .- c ./ (c .+ 2.0)
    e = d ./ (d .* d .+ 1.0) .+ d
    return e
end
@kernel shared_uses(x::Vector{Float64}, s::Float64) = begin
    e = nested_uses(x, s)
    out = sum(e .* e .- e) / sum(e)
end
@kernel extra_use(x::Vector{Float64}, s::Float64) = begin
    e = nested_uses(x, s)
    out = sum(e .* e .- e .+ e) / sum(e)
end
@traceable function counted(x)
    s = 0.0
    for v in x
        s += v
    end
    return s
end
@kernel loop_in_arm(x::Vector{Float64}, s::Float64) = out = s > 0 ? counted(x) : 0.0
@kernel mapped_sum(x::Vector{Float64}, m::Float64) = out = -sum(abs2, x .- m) / 2 + sum(exp, x)

@testset "A helper asks for types, holds vectors in a tuple and maps a sum" begin
    d = (a=0.5, r=[1.0, 2.0])
    @test evaluate(emit(by_type, d), d) ≈ native(by_type, d)
    @test_throws "one seed per column" emit(wrong_type, (a=0.5, r=[1.0 2.0]))
    d = (x=[0.1, 0.2], z=[0.3, 0.4], rate=0.5)
    @test evaluate(emit(tupled, d), d) ≈ native(tupled, d)
    d = (x=[0.5, -1.0], m=0.3)
    @test evaluate(emit(mapped_sum, d), d) ≈ native(mapped_sum, d)
    for x in (-3.0, -0.2)
        @test evaluate(emit(typed_bound, (; x)), (; x)) ≈ native(typed_bound, (; x))
    end
    @test_throws "a for loop" emit(loop_in_arm, (x=[0.5], s=1.0))
    # A local that many operations read is written once.
    d = (x=[0.5, -1.0], s=0.3)
    src = emit(shared_uses, d)
    extra = emit(extra_use, d)
    @test evaluate(extra, d) ≈ native(extra_use, d)
    # One more use adds at most the parentheses, operator and local name.
    @test 0 < length(extra.text) - length(src.text) <= length("( .+ shared1)")
    @test occursin("kernel_shared1(", src.text)
    @test evaluate(src, d) ≈ native(shared_uses, d)
    @test src.text == emit(shared_uses, (; d..., x=ones(50))).text
end

@kernel factor_density(K::Matrix{Float64}, y::Vector{Float64}) = begin
    (L, factored) = RK.rk_try_cholesky_lower(K)
    (z, ok) = RK.rk_try_triangular_solve(L, y)
    half = sum(log.(LinearAlgebra.diag(L)))
    out = ok ? -0.5 * sum(abs2.(z)) - half : -Inf
end
@kernel factor_twice(K::Matrix{Float64}, y::Vector{Float64}) = begin
    factor = RK.rk_try_cholesky_lower(K)
    L = factor[1]
    forward = RK.rk_try_triangular_solve(L, y)
    back = RK.rk_try_triangular_solve(L', forward[1])
    out = back[1]
end
@kernel factor_columns(K::Matrix{Float64}, B::Matrix{Float64}) = begin
    (L, ok) = RK.rk_try_cholesky_lower(K)
    (X, solved) = RK.rk_try_triangular_solve(L, B)
    out = X
end
@kernel factor_matrix(K::Matrix{Float64}) = begin
    (L, ok) = RK.rk_try_cholesky_lower(K)
    out = Matrix(L)
end
@kernel solve_lower(K::Matrix{Float64}, y::Vector{Float64}) = begin
    (x, ok) = RK.rk_try_triangular_solve(LinearAlgebra.LowerTriangular(K), y)
    out = ok ? sum(x) : -Inf
end
@kernel solve_upper(K::Matrix{Float64}, y::Vector{Float64}) = begin
    (x, ok) = RK.rk_try_triangular_solve(LinearAlgebra.UpperTriangular(K), y)
    out = ok ? sum(x) : -Inf
end
@kernel solve_full(K::Matrix{Float64}, y::Vector{Float64}) = begin
    (x, ok) = RK.rk_try_triangular_solve(K, y)
    out = x
end
@kernel throwing_factor(K::Matrix{Float64}) = begin
    L = RK.rk_cholesky_lower(K)
    out = L[1, 1]
end
@kernel rejecting_factor(K::Matrix{Float64}) = begin
    L = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
    out = L[1, 1]
end
@kernel ordinary_failure(K) = out = RK.rk_cholesky_lower(K, ArgumentError("bad data"))
const paired_products = RK._RowDots()
@kernel compact_products(a, w, rows, groups) = out = paired_products(a, w, rows, groups)
@kernel trial_factor(K) = out = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
@kernel fixed_covariance(x, y) = begin
    K = reshape(x, length(y), length(y))
    L = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
    out = L * y
end
@kernel inactive_factor(K) = out = K isa Matrix ? 1.0 :
    RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))[1, 1]
@kernel trial_sums(xs) = begin
    totals = plate(xs) do x
        sum(x)
    end
    out = plate(totals) do a
        K = reshape([a + 1.0, 0.3, 5.0, 1.0], 2, 2)
        L = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
        L[2, 2]
    end
end
@kernel trial_products(D, Y) = begin
    m = size(Y, 2)
    products = plate(axes(Y, 1)) do p
        K = reshape(D[p, :], m, m)
        L = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
        L * Y[p, :]
    end
    out = sum(sum.(products))
end
@kernel trial_upper(x) = begin
    entries = plate(x) do a
        K = reshape([a, 0.3, 5.0, 1.0], 2, 2)
        L = RK.rk_cholesky_lower(K, RK.FactorizationFailure("no factor"))
        L[1, 2]
    end
    out = entries[1]
end

@kernel two_sums(x::Vector{Float64}) = begin
    total = sum(x)
    squares = sum(abs2.(x))
end
@kernel taken_apart(x::Vector{Float64}) = begin
    both = two_sums(x)
    (a, b) = both
    out = a - b / 2
end

@testset "A kernel's named results are taken apart" begin
    d = (; x=[0.5, -1.5, 2.0])
    @test evaluate(emit(taken_apart, d; want=:out), d) ≈ native(taken_apart, d; want=:out) ≈ 1 - 6.5 / 2
end

@testset "A factorization returns Julia's flag" begin
    text(k, d) = emit(k, d; want=:out)
    agree(a, b) = size(a) == size(b) && all(isequal.(a, b) .| isapprox.(a, b; rtol=1e-12))
    # One program and one native kernel serve every matrix of a size.
    function compare(k, inputs)
        flat, julia = target(text(k, first(inputs))), RK.prepare(k; want=:out)
        for d in inputs
            @test agree(flat(d), julia(d...))
        end
    end
    T = [2.0 0 0; 0.3 1.5 0; 0.1 0.2 1.0]
    A = T * T'
    with(i, j, v) = (C = copy(A); C[i, j] = v; C)
    y, B = [1.0, 2.0, 3.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    good = [A, with(1, 3, 7.0), with(1, 2, NaN)]
    bad = [with(2, 2, -1.0), ones(3, 3), with(3, 1, NaN), with(2, 2, 0.0), with(1, 1, NaN)]
    density = RK.prepare(factor_density; want=:out)
    @test all(K -> isfinite(density(K, y)), good)
    @test all(K -> density(K, y) == -Inf, bad)
    compare(factor_density, [(; K, y) for K in [good; bad]])
    compare(factor_twice, [(; K, y) for K in [good; bad]])
    compare(factor_columns, [(; K, B) for K in [good; bad]])
    compare(factor_matrix, [(; K) for K in [good; bad]])
    # A solve reads one triangle, and fails where a diagonal entry is zero or NaN.
    for k in (solve_lower, solve_upper)
        compare(k, [(; K, y) for K in (A, with(2, 2, -1.0), with(2, 2, 0.0), with(3, 3, NaN))])
    end
    # Julia can compute some entries here. The target must not stop.
    d = (K=with(1, 1, Inf), y)
    @test isnan(evaluate(text(solve_lower, d), d))
    @test_throws "LowerTriangular or UpperTriangular" text(solve_full, (K=A, y))
    @test_throws "square" text(factor_matrix, (; K=ones(2, 3)))
    @test_throws "incompatible" text(factor_density, (K=A, y=[1.0, 2.0]))
    # FlatPPL cannot propagate ordinary exceptions to its caller.
    for k in (throwing_factor, ordinary_failure)
        @test_throws "rk_try_cholesky_lower returns a flag" text(k, (; K=A))
    end
    compare(rejecting_factor, [(; K) for K in good])
    compare(trial_factor, [(; K) for K in good])
    trial = target(text(rejecting_factor, (; K=A)))
    @test all(K -> isnan(trial((; K))), bad)
    compare(inactive_factor, [(; K) for K in bad])
    @test_throws "square" text(trial_factor, (; K=ones(2, 3)))
end

@testset "A compact table pairs its rows with the selected groups" begin
    data = (a=[1.0 0.3; 0.4 2.0], w=[0.6 -1.2; 1.5 2.0], rows=[1, 2, 1], groups=[2, 1, 1])
    src = emit(compact_products, data; want=:out)
    for d in (data, (; data..., rows=[1]), (; data..., w=data.w[:, 1:1]),
              (; data..., rows=[1, 2, 1, 2], groups=[1, 1, 2, 2]))
        @test emit(compact_products, d; want=:out).text == src.text
        @test evaluate(src, d) ≈ native(compact_products, d; want=:out)
    end
    @test_throws "row index outside" emit(compact_products, (; data..., groups=[3]); want=:out)
    @test_throws "unequal matrix" emit(compact_products, (; data..., groups=[2, 1]); want=:out)
end

@testset "A failed Cholesky trial rejects the point across a plate" begin
    data = (D=[0.6 0.3 5.0 1.0; 1.5 0.3 -2.0 1.0], Y=[0.4 -1.2; 1.0 2.0])
    src = emit(trial_products, data; want=:out)
    flat = target(src)
    @test flat(data) ≈ native(trial_products, data; want=:out)
    @test !occursin("no factor", src.text)
    @test occursin("broadcast(", src.text)
    larger = (D=repeat([2.0 0.1 0.2 7.0 1.0 0.3 -2.0 5.0 1.1], 7), Y=ones(7, 3))
    @test emit(trial_products, larger; want=:out).text == src.text
    @test flat(larger) ≈ native(trial_products, larger; want=:out)
    bad = (D=copy(data.D), Y=data.Y)
    bad.D[2, 4] = 0.0
    @test_throws RK.FactorizationFailure native(trial_products, bad; want=:out)
    @test isnan(flat(bad))
    @test flat(data) ≈ native(trial_products, data; want=:out)

    # Neither a structural zero nor selecting a different cell can hide
    # Julia's exception. Only a trial, never fixed data, can be rejected.
    good = (; x=[1.0, 2.0])
    failed = (; x=[1.0, -1.0])
    upper = target(emit(trial_upper, good; want=:out))
    @test upper(good) == 0.0
    @test isnan(upper(failed))
    @test_throws "fixed matrix" emit(trial_upper, failed; want=:out, fixed=(:x,))
    data = (x=[-1.0, 0.0, 0.0, 1.0], y=ones(2))
    @test_throws "fixed matrix" emit(fixed_covariance, data; want=:out, fixed=(:x,))
    @test_throws "empty input" emit(trial_upper, (; x=Float64[]); want=:out)

    xs = [[0.5], Float64[], [0.2, 0.1]]
    sums = target(emit(trial_sums, (; xs); want=:out))
    @test sums((xs=RK.flatppl_segments(xs),)) ≈ native(trial_sums, (; xs); want=:out)
    xs[3][2] = -2.0
    @test all(isnan, sums((xs=RK.flatppl_segments(xs),)))
end

@kernel built_blocks(D::Matrix{Float64}, Y::Matrix{Float64}, len::Float64) = begin
    m = size(Y, 2)
    out = plate(axes(Y, 1)) do p
        K = exp.(reshape(D[p, :], m, m) ./ (-len))
        (L, factored) = RK.rk_try_cholesky_lower(K)
        (z, ok) = RK.rk_try_triangular_solve(L, Y[p, :])
        half = sum(log.(LinearAlgebra.diag(L)))
        ok ? -0.5 * sum(abs2.(z)) - half : -Inf
    end
end
@kernel cell_sums(D::Matrix{Float64}) = begin
    out = plate(axes(D, 1)) do p
        sum(reshape(D[p, :], 2, 3))
    end
end
@kernel cell_quadratic(D::Matrix{Float64}, Y::Matrix{Float64}, m::Int, s::Vector{Float64}) = begin
    out = plate(axes(Y, 1), s) do p, a
        K = reshape(a .* D[p, :] .+ 1.7, :, m)
        sum((K * Y[p, :]) .* Y[p, :])
    end
end
@kernel shared_distances(H::Matrix{Float64}, y::Vector{Float64}, lens::Vector{Float64}) = begin
    out = plate(lens) do len
        (L, ok) = RK.rk_try_cholesky_lower(exp.(H ./ (-len)))
        (z, solved) = RK.rk_try_triangular_solve(L, y)
        solved ? sum(z) : -Inf
    end
end
@kernel cell_solutions(D::Matrix{Float64}, Y::Matrix{Float64}) = begin
    out = plate(axes(Y, 1)) do p
        (L, ok) = RK.rk_try_cholesky_lower(reshape(D[p, :], size(Y, 2), size(Y, 2)))
        (z, solved) = RK.rk_try_triangular_solve(L, Y[p, :])
        z
    end
end
@kernel vector_blocks(blocks::Vector{Vector{Float64}}, m::Int) = begin
    out = plate(blocks) do x
        sum(LinearAlgebra.diag(reshape(x, m, m)))
    end
end
pair_factor(r, s) = RK.rk_try_cholesky_lower(reshape([s, r, r, s], 2, 2))
@kernel pair_blocks(r::Vector{Float64}, s::Vector{Float64}) = begin
    out = plate(r, s) do a, b
        (L, ok) = pair_factor(a, b)
        half = sum(log.(LinearAlgebra.diag(L)))
        ok ? half : -Inf
    end
end
@kernel one_pair(r::Float64, s::Float64) = begin
    (L, ok) = pair_factor(r, s)
    out = sum(LinearAlgebra.diag(L))
end
ends(a, b) = [a, b, a - b]
@kernel cell_vectors(r::Vector{Float64}, s::Vector{Float64}, y::Vector{Float64}) = begin
    out = plate(r, s) do a, b
        sum(ends(a, b) .* y)
    end
end
@kernel scaled_copies(x::Vector{Float64}, a::Vector{Float64}) = begin
    out = plate(a) do s
        x .* s
    end
end
@kernel cell_row_counts(D::Matrix{Float64}, ms::Vector{Int}) = begin
    out = plate(axes(D, 1), ms) do p, m
        sum(reshape(D[p, :], m, 3))
    end
end

# A package can translate its own function to a matrix.
package_square(x) = reshape(x, 2, 2)
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(package_square), args)
    F = ReactiveKernelsFlatPPL._FlatPPL
    F.stack_columns(only(args), F.Term("2", Int, nothing, (2, 2)), 2, 2, Matrix{Float64})
end
@kernel package_matrix(x::Vector{Float64}, y::Vector{Float64}) = begin
    out = sum(package_square(x) * y)
end

@testset "Each cell of a plate forms and factors its own matrix" begin
    text(k, d) = emit(k, d; want=:out)
    flat(x) = x isa AbstractVector{<:AbstractVector} ? reduce(vcat, x) : x
    given(x) = x isa Vector{Vector{Float64}} ? RK.flatppl_segments(x) : x
    function check(k, d, kernel=RK.prepare(k; want=:out))
        src, julia = text(k, d), flat(kernel(d...))
        result = flat(evaluate(src, map(given, d)))
        @test src.dims == size(julia)
        @test size(result) == size(julia)
        @test all(isequal.(result, julia) .| isapprox.(result, julia; rtol=1e-12))
        src, julia
    end
    distances(n, m) = reduce(vcat, [vec(float(i) .* abs.((1:m) .- (1:m)'))' for i in 1:n])
    y(n, m) = sin.((1:n) .+ 2 .* (1:m)')
    # One text serves every number of cells and every size of the matrices.
    blocks = RK.prepare(built_blocks; want=:out)
    first_text, reported = check(built_blocks, (D=distances(2, 3), Y=y(2, 3), len=1.0), blocks)
    @test all(isfinite, reported)
    for (n, m) in ((1, 3), (7, 3), (2, 5))
        src, _ = check(built_blocks, (D=distances(n, m), Y=y(n, m), len=0.7), blocks)
        @test src.text == first_text.text
    end
    # A kernel prepared after them for one cell of one entry.
    src, _ = check(built_blocks, (D=distances(1, 1), Y=y(1, 1), len=0.7))
    @test src.text == first_text.text
    # A matrix without a factor fails its own cell only.
    D = distances(3, 3)
    D[2, :] .= 0
    _, values = check(built_blocks, (D, Y=y(3, 3), len=1.0), blocks)
    @test isfinite.(values) == [true, false, true]

    check(cell_sums, (; D=y(4, 6)))
    check(shared_distances, (H=reshape(D[1, :], 3, 3), y=[0.3, -0.2, 0.5], lens=[0.5, 1.0, 2.0]))
    check(cell_solutions, (D=exp.(-distances(2, 3)), Y=y(2, 3)))
    check(vector_blocks, (blocks=[[1.0, 2, 3, 4], [5.0, 6, 7, 8], [0.5, 0, 0, 1]], m=2))
    check(pair_blocks, (r=[0.5, 2.0, -0.25], s=[1.0, 1.0, 2.0]))
    check(cell_vectors, (r=[0.5, 2.0], s=[1.0, -1.0], y=[0.1, 0.2, 0.3]))
    @test evaluate(text(one_pair, (r=0.5, s=1.0)), (r=0.5, s=1.0)) ≈ native(one_pair, (r=0.5, s=1.0); want=:out)
    check(package_matrix, (x=[1.0, 2.0, 3.0, 4.0], y=[0.5, -1.0]))
    # The first attempt as columns leaves neither a constant nor a function.
    src, _ = check(cell_quadratic, (D=y(2, 9), Y=y(2, 3), m=3, s=[0.5, 2.0]))
    @test isempty(src.constants)
    @test allunique(first.(split.(split(src.text, "\n"), "(")))
    # As many entries as cells still means one vector per cell.
    for n in (2, 3)
        check(scaled_copies, (x=[1.0, 2.0, 3.0], a=collect(1.0:n)))
    end
    # FlatPPL fixes array sizes before it sees the values of a cell.
    @test_throws "that all cells share" text(cell_row_counts, (D=y(2, 6), ms=[2, 2]))
    @test_throws "incompatible" text(cell_sums, (; D=y(4, 5)))
end

# Every cell reads the same number, whether the plate iterates it or a cell
# captures it.
@kernel first_of(u, shape, scale) = begin
    return scale * u[1]
end
@kernel number_iterated(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        r = [p]
        s * r[1]
    end
end
@kernel number_captured(w::Vector{Float64}, a::Float64) = begin
    out = plate(w) do p
        r = [p]
        a * r[1]
    end
end
@kernel number_passed(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        first_of([p], (), s)
    end
end
@kernel number_first(a::Float64, w::Vector{Float64}, b::Float64) = begin
    out = plate(exp(a), w, b) do s, p, t
        r = [p, s]
        t * r[1] * r[2]^2
    end
end
@kernel number_alone(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        r = [p]
        r[1] > 0 ? s : -s
    end
end
@kernel number_selects(w::Vector{Float64}, k::Int, flag::Bool) = begin
    out = plate(w, k, flag) do p, j, f
        r = [p, 2 * p]
        f ? j * r[j] : 0.0
    end
end
@kernel number_joined(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        [p, s * p]
    end
end
@kernel number_of_rows(M::Matrix{Float64}, a::Float64) = begin
    out = plate(eachrow(M), a) do r, s
        s * sum(r)
    end
end
@kernel number_as_size(D::Matrix{Float64}, m::Int, len::Float64) = begin
    out = plate(axes(D, 1), m, len) do p, rows, l
        K = reshape(D[p, :] ./ l, rows, 3)
        sum(K * [1.0, 2.0, 3.0])
    end
end
@kernel number_in_scan(seeds::Vector{Float64}, m::Int, phi::Float64) = begin
    out = plate(seeds, m, phi) do seed, steps, a
        path = scan(1:steps; init=seed) do carry, t
            y = a * carry + t
            (y, y)
        end
        sum(path)
    end
end

@testset "A plate iterates a number beside its vectors" begin
    text(k, d) = emit(k, d; want=:out)
    flat(x) = x isa AbstractVector{<:AbstractVector} ? reduce(vcat, x) : x
    w = [0.1, -0.2, 0.3]
    M = [1.0 2.0; 3.0 4.0; -5.0 6.0]
    for (k, d) in ((number_iterated, (; w, a=2.0)), (number_passed, (; w, a=2.0)),
                   (number_iterated, (w=[0.7], a=2.0)),
                   (number_first, (a=0.4, w, b=-1.5)), (number_alone, (; w, a=2.0)),
                   (number_selects, (; w, k=2, flag=true)), (number_joined, (; w, a=2.0)),
                   (number_of_rows, (; M, a=0.5)), (number_as_size, (D=reshape(1.0:12.0, 2, 6) .+ 0, m=2, len=0.5)),
                   (number_in_scan, (seeds=w, m=3, phi=0.5)))
        src, julia = text(k, d), flat(native(k, d; want=:out))
        @test src.dims == size(julia)
        @test flat(evaluate(src, d)) ≈ julia
    end
    # The text is that of a captured number, for any number of cells.
    d = (; w, a=2.0)
    @test text(number_iterated, d).text == text(number_captured, d).text
    @test text(number_iterated, d).text == text(number_iterated, (w=ones(300), a=2.0)).text
end

# A change of variables can have the same Jacobian in every cell.
@kernel constant_logjac(u, shape, scale) = begin
    return log(2.0)
end
@kernel same_term(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        constant_logjac([p], (), s)
    end
end
@kernel same_number(w::Vector{Float64}, a::Float64) = begin
    out = plate(w, a) do p, s
        s
    end
end
@kernel same_over_index(w::Vector{Float64}, a::Float64) = begin
    out = plate(eachindex(w)) do i
        exp(a)
    end
end
@kernel same_over_matrix(M::Matrix{Float64}, a::Float64) = begin
    cells = plate(M) do p
        a
    end
    out = sum(cells)
end
@kernel same_over_grid(x::Vector{Float64}, M::Matrix{Float64}, a::Float64) = begin
    cells = plate(x, M) do p, q
        a
    end
    out = sum(cells)
end
@kernel same_over_blocks(x::Vector{Vector{Float64}}, a::Float64) = begin
    out = plate(x) do v
        2 * a
    end
end

@testset "A cell can ignore what the plate iterates" begin
    text(k, d) = emit(k, d; want=:out)
    given(x) = x isa Vector{Vector{Float64}} ? RK.flatppl_segments(x) : x
    w = [0.1, -0.2, 0.3]
    M = [1.0 2.0; 3.0 4.0; -5.0 6.0]
    for (k, d) in ((same_term, (; w, a=2.0)), (same_number, (; w, a=2.0)), (same_number, (w=[0.7], a=2.0)),
                   (same_over_index, (; w, a=0.4)), (same_over_matrix, (; M, a=2.0)),
                   (same_over_grid, (; x=w, M, a=2.0)),
                   (same_over_blocks, (x=[[1.0, 2.0], Float64[], [3.0]], a=2.0)))
        src, julia = text(k, d), native(k, d; want=:out)
        @test src.dims == size(julia)
        @test evaluate(src, map(given, d)) ≈ julia
    end
    @test text(same_term, (; w, a=2.0)).text == text(same_term, (w=ones(300), a=2.0)).text
end

@traceable scaled(v) = v * 0.25 - 1.0e-3
@kernel first_entries(u::Vector{Float64}, J::Int) = out = sum(scaled.(u[1:J]))
@kernel all_entries(u::Vector{Float64}) = out = sum(scaled.(u))
@kernel stepped(u::Vector{Float64}, J::Int) = begin
    path = scan(1:J; init=0.0) do carry, i
        y = carry * -0.5 + u[i]
        (y, y)
    end
    out = sum(path)
end

@testset "Constants are in the text if an input is an integer" begin
    # The engine reads J as a size only if no function reads the data record.
    d = (u=[0.3, -0.2, 0.5], J=2)
    for k in (first_entries, stepped)
        src = emit(k, d; want=:out)
        @test isempty(src.constants)
        @test !occursin("bound.", src.text)
        @test evaluate(src, d) ≈ native(k, d; want=:out)
    end
    @test length(emit(all_entries, (; d.u); want=:out).constants) == 2
end

@kernel interval(lo::Real, hi::Real, u::Float64) = out = RK.rk_affine_logistic(lo, hi, u)
@kernel interval_dotted(lo::Vector{Float64}, u::Vector{Float64}) =
    out = sum(RK.rk_affine_logistic.(lo, 1.5, u))
@kernel interval_cells(lo::Float64, u::Vector{Float64}) = begin
    y = plate(u) do v
        RK.rk_affine_logistic(lo, 1.5, v)
    end
    out = sum(y)
end
@kernel weighted_graph(u::Float64) = begin
    y::Float64 = sum(u * k for k in 1:3; init=0.0)
    dy::Float64 = 6.0
    return y, dy
end
const weighted = scalar_derivative_rule(weighted_graph; primal=:y, partials=(u=:dy,), name=:weighted)
@kernel weighted_call(u::Float64) = out = weighted(u)
@kernel weighted_dotted(u::Vector{Float64}) = out = sum(weighted.(u))

@testset "A derivative rule with a split or summed operation" begin
    u = [0.3, -0.2, 0.5]
    for (k, d) in ((interval, (lo=-1.0, hi=1.5, u=0.3)), (interval, (lo=0, hi=2, u=-40.0)),
                   (interval_dotted, (lo=[-1.0, 0.0, 1.0], u)), (interval_cells, (lo=-1.0, u)),
                   (weighted_call, (; u=0.3)), (weighted_dotted, (; u)))
        @test evaluate(emit(k, d; want=:out), d) ≈ native(k, d; want=:out)
    end
end

@kernel ordered_values(u::Vector{Float64}) = begin
    n = length(u)
    out = cumsum(vcat(view(u, 1:min(1, n)), exp.(view(u, 2:n))))
end
@kernel leading(u::Vector{Float64}) = out = sum(view(u, 1:min(length(u), 1)))
@kernel all_entries_of(u::Vector{Float64}) = out = sum(view(u, 1:max(1, length(u))))
@kernel leading_row(A::Matrix{Float64}) = out = sum(A[1:min(1, size(A, 1)), 1])
@kernel leading_two(u::Vector{Float64}) = out = sum(view(u, 1:min(2, length(u))))
@kernel leading_some(u::Vector{Float64}, m::Int) = out = sum(view(u, 1:min(m, length(u))))

@testset "An array has at least one entry, so min(1, n) is a fixed size" begin
    # FlatPPL cannot compile an array whose size is a min or a max.
    for (k, inputs) in ((ordered_values, [(; u=[0.3, -0.2, 0.5]), (; u=ones(7))]),
                        (leading, [(; u=[0.3, -0.2]), (; u=[2.0])]),
                        (all_entries_of, [(; u=[0.3, -0.2]), (; u=[2.0])]),
                        (leading_row, [(; A=[1.0 2.0; 3.0 4.0]), (; A=[5.0 6.0])]))
        texts = map(d -> emit(k, d; want=:out), inputs)
        @test allequal(src.text for src in texts)
        @test !occursin(r"min|max", first(texts).text)
        for (src, d) in zip(texts, inputs)
            @test evaluate(src, d) ≈ native(k, d; want=:out)
        end
    end
    # The length decides these, so the text keeps the calculation.
    for (k, d) in ((leading_two, (; u=[0.3, -0.2, 0.5])), (leading_some, (u=[0.3, -0.2, 0.5], m=1)))
        src = emit(k, d; want=:out)
        @test occursin("min(", src.text)
        @test evaluate(src, d) ≈ native(k, d; want=:out)
    end
end

# A copied view is a Vector, so it selects the first method.
entry_of(x::Vector{Float64}) = x[1]
entry_of(x) = x[2]
@kernel copied_view(u::Vector{Float64}) = begin
    x = copy(view(u, 1:2))
    out = sum(x)
end
@kernel copy_method(u::Vector{Float64}) = out = entry_of(copy(view(u, 1:2)))
@kernel view_method(u::Vector{Float64}) = out = entry_of(view(u, 1:2))
@kernel array_method(u::Vector{Float64}) = out = entry_of(Vector(view(u, 1:2)))
@kernel copied_index(u::Vector{Float64}, g::Vector{Int}) = out = sum(u[copy(g)] .* u[copy(1:length(g))])
@kernel copied_matrix(m::Matrix{Float64}) = out = sum(copy(transpose(m)) * m[:, 1])
@kernel copied_row(m::Matrix{Float64}, g::Vector{Int}) = out = plate(eachindex(g)) do i
    copy(m[g[i], :])
end
@kernel copied_cells(t::Vector{Vector{Float64}}, a::Vector{Float64}) = begin
    y = plate(t, a) do x, s
        copy(s) * sum(copy(x))
    end
    out = sum(y)
end
@kernel copied_in_arm(u::Vector{Float64}, s::Float64) = out = s > 0 ? sum(log.(copy(u))) : s
# The first state of this recurrence is positive, the others are not.
@kernel positive_start(u::Vector{Float64}) = begin
    n = length(u)
    steps = vcat(exp(u[1]), copy(view(u, 2:n)))
    path = scan(2:n; init=steps[1], include_init=true) do h, t
        z = 0.5 * h + steps[t]
        (z, z)
    end
    out = sum(path)
end

@testset "A copy has the values of its original and Julia's type" begin
    u = [0.3, 0.2, 0.7]
    for (k, d) in ((copied_view, (; u)), (copy_method, (; u)), (view_method, (; u)), (array_method, (; u)),
                   (copied_index, (; u, g=[3, 1])), (copied_matrix, (; m=[1.0 2.0; 3.0 5.0])),
                   (copied_in_arm, (; u, s=1.0)), (copied_in_arm, (; u=-u, s=-1.0)), (positive_start, (; u)))
        @test evaluate(emit(k, d; want=:out), d) ≈ native(k, d; want=:out)
    end
    @test native(copy_method, (; u); want=:out) != native(view_method, (; u); want=:out)
    @test emit(copied_view, (; u); want=:out).text == "kernel(port1) = sum(port1[indicesof(zeros(2))])"
    @test_throws "index outside" emit(copied_index, (; u, g=[4, 1]); want=:out)
    # The rows of a plate stay the rows of one array.
    d = (m=[1.0 2.0; 3.0 5.0], g=[2, 1, 2])
    @test emit(copied_row, d; want=:out).dims == (3, 2)
    d = (t=[[0.1, 0.2], Float64[], [0.4]], a=[1.0, 2.0, 3.0])
    @test evaluate(emit(copied_cells, d; want=:out), (; d..., t=RK.flatppl_segments(d.t))) ≈
          native(copied_cells, d; want=:out)
end

@kernel dotted_rows(w::Vector{Float64}) = begin
    rows = vcat.(1 .- w, w)
    cells = plate(rows) do r
        log(r[1]) + 2 * log(r[2])
    end
    out = sum(cells)
end
@kernel cell_rows(w::Vector{Float64}) = begin
    cells = plate(w) do p
        r = vcat(1 - p, p)
        log(r[1]) + 2 * log(r[2])
    end
    out = sum(cells)
end
three_weights(p, q) = [1 - p - q, p, q]
@kernel helper_rows(w::Vector{Float64}, q::Float64) = begin
    rows = three_weights.(w, q)
    cells = plate(rows, w) do r, p
        log(r[1]) * sum(r .* r) + r[3] * p
    end
    out = sum(cells)
end
@kernel row_calls(w::Vector{Float64}) = begin
    rows = vcat.(1 .- w, w)
    out = sum(sum.(rows) .* getindex.(rows, 2))
end
@kernel longer_rows(w::Vector{Float64}, a::Float64) = out = vcat.(vcat.(1 .- w, w), a)
@kernel shared_part(w::Vector{Float64}, v::Vector{Float64}) = begin
    cells = plate(w) do p
        r = vcat(p, v)
        sum(r .* r)
    end
    out = sum(cells)
end
# A mixture with weights of its own in every row, which it checks first.
@kernel weighted_rows(y::Vector{Float64}, eta::Vector{Float64}, m::Vector{Float64}) = begin
    w = 1 ./ (1 .+ exp.(.-eta))
    rows = vcat.(1 .- w, w)
    cells = plate(y, rows) do v, r
        if length(r) == 2 && isfinite(r[1]) && isfinite(r[2]) && r[1] >= 0 && r[2] >= 0 &&
           abs(sum(r) - 1) <= 1e-8
            log(r[1] * exp(-0.5 * (v - m[1])^2) + r[2] * exp(-0.5 * (v - m[2])^2))
        else
            -Inf
        end
    end
    out = sum(cells)
end
@kernel ragged_rows(t::Vector{Vector{Float64}}, a::Vector{Float64}) = out = vcat.(t, a)

@testset "Each row of a plate has a small vector of its own" begin
    w = [0.1, 0.2, 0.3]
    for (k, d) in ((dotted_rows, (; w)), (cell_rows, (; w)), (helper_rows, (; w, q=0.25)), (row_calls, (; w)),
                   (shared_part, (; w, v=[0.5, -1.0])),
                   (weighted_rows, (y=[0.4, -1.0, 2.0], eta=[0.3, -2.0, 0.0], m=[-1.0, 1.5])),
                   (weighted_rows, (y=[0.4, -1.0, 2.0], eta=[0.3, NaN, 0.0], m=[-1.0, 1.5])))
        src = emit(k, d; want=:out)
        @test evaluate(src, d) ≈ native(k, d; want=:out)
        # The number of rows does not change the text.
        rows(x) = x isa Vector && length(x) == 3 ? [x; x; x] : x
        @test emit(k, map(rows, d); want=:out).text == src.text
        one(x) = x isa Vector && length(x) == 3 ? x[1:1] : x
        @test emit(k, map(one, d); want=:out).text == src.text
    end
    @test native(dotted_rows, (; w); want=:out) ≈ -10.917170630418932
    # A result with a vector per row joins them in order.
    d = (; w, a=0.5)
    src = emit(longer_rows, d; want=:out)
    @test src.dims == (9,)
    @test evaluate(src, d) ≈ reduce(vcat, native(longer_rows, d; want=:out))
    @test_throws "ragged cells" emit(ragged_rows, (t=[[1.0], [2.0, 3.0]], a=[0.5, 1.0]); want=:out)
end

end

# What the cells of a plate read as arrays: a shared matrix of flags, a block of
# a packed vector, and a vector of the group at the index of an inner plate.
module FlatPPLCellArrayTests

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
import SpecialFunctions, LogExpFunctions, LinearAlgebra
using ReactiveKernels: @kernel, plate, scan

using ..FlatPPLValues: evaluate

const V = Vector{Float64}
emit(k, d) = RK.flatppl_source(k, d; want=:out)
native(k, d) = RK.prepare(k; want=:out)(values(d)...)
given(x) = x isa Union{Vector{V},Vector{Vector{Int}}} ? RK.flatppl_segments(x) : x
flat(x) = x isa AbstractVector{<:AbstractVector} ? reduce(vcat, x) : x
# The written text has Julia's value, in cell order.
function check(k, d)
    src, julia = emit(k, d), flat(native(k, d))
    @test src.dims == size(julia)
    @test flat(evaluate(src, map(given, d))) ≈ julia
    src
end

@kernel indexed_steps(y, positions, weights, scale) = begin
    out = plate(eachindex(y), y) do i, v
        selected = weights[positions[i]] .* scale[1]
        path = scan(1:length(v); init=0.0) do carry, j
            next = carry + selected[1] * v[j]
            (next, next)
        end
        sum(path)
    end
end
@testset "A scan cell indexes a shared column of integer vectors" begin
    weights, scale = [0.6, 1.2], [0.5]
    d = (; y=[[0.3, -0.5], [0.2, 0.1], [0.4, 0.7]], positions=[[1], [2], [1]], weights, scale)
    text = check(indexed_steps, d).text
    @test count("scan(", text) == 1
    for (y, positions) in (([[0.4]], [[2]]), ([[0.3, 0.5], [0.2, -0.4]], [[2, 1], [1, 2]]),
                           ([[0.1, 0.3, 0.4], [0.5, 0.8, 0.2]], [[1, 2, 1], [2, 2, 1]]))
        @test check(indexed_steps, (; y, positions, weights, scale)).text == text
    end
    # Even an unused entry of the gather must be in bounds.
    for bad in (0, 3)
        @test_throws "index outside" emit(indexed_steps, (; d..., positions=[[1, 2], [2, bad], [1, 1]]))
    end
    for positions in ([[1], [1, 2], [2]], [Int[], Int[], Int[]])
        @test_throws "equal nonempty cell lengths" emit(indexed_steps, (; d..., positions))
    end
end

@kernel linear_steps(y, positions, weights) = begin
    out = plate(eachindex(y), y) do i, v
        selected = weights[vec(positions)[i]]
        path = scan(selected; init=0.0) do carry, w
            next = carry + w * v[1]
            (next, next)
        end
        sum(path)
    end
end
@testset "vec keeps one vector of integer positions per scan cell" begin
    weights = [0.6, 1.2]
    d = (; y=[[1.0], [2.0], [3.0]], positions=[[2, 1], [1, 1], [1, 2]], weights)
    text = check(linear_steps, d).text
    @test count("scan(", text) == 1
    for (y, positions) in (([[0.4]], [[2]]), ([[0.3, 0.5], [0.2, -0.4]], [[1, 2, 1], [2, 2, 1]]))
        @test check(linear_steps, (; y, positions, weights)).text == text
    end
    for bad in (0, 3)
        @test_throws "index outside" emit(linear_steps, (; d..., positions=[[1], [bad], [1]]))
    end
    for positions in ([[1], [1, 2], [2]], [Int[], Int[], Int[]])
        @test_throws "equal nonempty cell lengths" emit(linear_steps, (; d..., positions))
    end
end

@kernel sized_steps(y, column) = begin
    out = plate(eachindex(y), y) do i, v
        path = scan(2:length(column[i]); init=0.0) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        sum(path)
    end
end
@kernel sized_prefix(y, column) = begin
    out = plate(eachindex(y), y) do i, v
        n = length(vcat(0.0, column[i]))
        path = scan(1:(n - 1); init=0.0) do carry, j
            next = carry + v[j]
            (next, next)
        end
        sum(path)
    end
end
@kernel counted_steps(y, counts) = begin
    out = plate(eachindex(y), y) do i, v
        path = scan(2:counts[i]; init=0.0) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        sum(path)
    end
end
@kernel ordered_steps(y, counts, order) = begin
    out = plate(order, y) do i, v
        path = scan(2:counts[i]; init=0.0) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        sum(path)
    end
end
@kernel counted_path(y, counts, seeds, indices, rows) = begin
    out = plate(eachindex(y), y) do i, v
        path = scan(2:counts[i]; init=seeds[i], include_init=true) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        sum(path[indices[rows[i]]])
    end
end
@kernel two_clocks(y, counts, seeds, indices, rows) = begin
    out = plate(eachindex(seeds)) do i
        v = y[i]
        path = scan(2:counts[i]; init=seeds[i], include_init=true) do carry, j
            next = carry + v[j - 1]
            (next, next)
        end
        x = path[indices[rows[i]]]
        n = length(x)
        delta = x[2:n] .- x[1:(n - 1)]
        state = scan(2:n; init=x[1], include_init=true) do carry, j
            next = carry * seeds[i] + delta[j - 1]
            (next, next)
        end
        sum(state)
    end
end
@testset "Each scan takes its own bound count" begin
    y = [[1., 2.], [10., 20.], [100., 200.]]
    text = check(counted_steps, (; y, counts=[2, 2, 2])).text
    @test occursin("filter(", text)
    for counts in ([1, 3, 2], [3, 1, 2], [3, 3, 3], [1, 1, 1], [0, -1, 3])
        @test check(counted_steps, (; y, counts)).text == text
    end
    for d in ((; y=[[1.], [10., 20.], Float64[]], counts=[2, 3, 1]),
              (; y=[Float64[]], counts=[1]),
              (; y=[ones(i) for i in 1:32], counts=collect(2:33)))
        @test check(counted_steps, d).text == text
    end
    # The same total as the first binding would read subject 3's
    # first value as subject 2's third if we checked only the flat index.
    @test_throws "index outside a scan cell" emit(counted_steps, (; y, counts=[1, 4, 1]))
    @test_throws "index outside" emit(counted_steps, (; y, counts=[2, 2]))
    @test_throws "index outside" emit(counted_steps, (; y, counts=[1, 10^9, 1]))
    @test_throws ArgumentError emit(counted_steps, (; y, counts=[2.0, 2.0, 2.0]))

    by_id = (; y, counts=[1, 3, 2], order=[1, 2, 3])
    ordered = check(ordered_steps, by_id).text
    @test check(ordered_steps, (; by_id..., order=[3, 1, 2])).text == ordered
    @test_throws ArgumentError emit(ordered_steps, (; by_id..., order=[2, 2, 3]))

    d = (; y, counts=[1, 3, 2], seeds=[0.1, 0.2, 0.3],
         indices=[1, 3, 1, 2, 1], rows=[[1], [2, 3], [4, 5]])
    seeded = check(counted_path, d).text
    @test check(counted_path, (; d..., counts=[1, 1, 1], indices=ones(Int, 5))).text == seeded
    @test_throws "index outside" emit(counted_path, (; d..., counts=[3, 1, 2]))
    @test_throws "index outside" emit(counted_path, (; d..., rows=[[1], [2, 3], [4, 6]]))

    # Each observation chooses an event. A second scan restarts on
    # observation boundaries, independent of the number of events.
    daily = (; d..., rows=[[1, 1], [2, 3, 2], [4, 5]])
    clock = check(two_clocks, daily).text
    @test check(two_clocks, (; daily..., counts=[1, 1, 1], indices=ones(Int, 5))).text == clock
end
@testset "A range can use the size of a shared vector selected by a scan cell" begin
    for (k, extra) in ((sized_steps, 1), (sized_prefix, 0))
        data(n, m) = (; y=[collect(1.0:m) .+ i for i in 1:n], column=[zeros(m + extra) for _ in 1:n])
        text = check(k, data(3, 1)).text
        @test count("scan(", text) == 1
        for (n, m) in ((1, 3), (2, 2), (5, 7))
            @test check(k, data(n, m)).text == text
        end
    end
    y = [[0.1, 0.2], [0.3, 0.4]]
    @test_throws "equal nonempty" emit(sized_steps, (; y, column=[zeros(2), zeros(3)]))
    @test_throws "empty scan" emit(sized_steps, (; y, column=[zeros(1), zeros(1)]))
    @test_throws "index outside" emit(sized_steps, (; y, column=[zeros(4), zeros(4)]))
end

@kernel flags(r::V, d::Matrix{Float64}) = begin
    rows = 1:size(d, 1)
    same = rows .== transpose(rows)
    w = plate(r) do s
        sum(ifelse.(same, 1.0, exp.(-s .* d)))
    end
    out = sum(w)
end
# The cell needs a matrix of its own beside the flags.
@kernel flagged_factor(r::V, d::Matrix{Float64}) = begin
    rows = 1:size(d, 1)
    same = rows .== transpose(rows)
    out = plate(r) do s
        K = ifelse.(same, 2.0, exp.(-s .* d))
        (L, ok) = RK.rk_try_cholesky_lower(K)
        half = sum(log.(LinearAlgebra.diag(L)))
        ok ? half : -Inf
    end
end

@testset "Every cell reads the same matrix of flags" begin
    d(n) = [abs(sin(i - j)) for i in 1:n, j in 1:n]
    for k in (flags, flagged_factor)
        src = check(k, (r=[0.3, 0.7], d=d(2)))
        for (cells, n) in ((1, 2), (2, 1), (5, 3))
            @test check(k, (r=collect(1.0:cells) ./ 4, d=d(n))).text == src.text
        end
    end
end

ranges(offsets) = [(offsets[i]+1):offsets[i+1] for i in 1:length(offsets)-1]
block(x, dims::Tuple{Int}) = x
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(ranges), args) =
    ReactiveKernelsFlatPPL._FlatPPL.block_ranges(ctx, only(args))
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(block), args) =
    ReactiveKernelsFlatPPL._FlatPPL.cell_vector(args...)

@kernel block_scan(z, offsets, dims, pick) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    ends = plate(views) do v
        h = scan(v; init=0.0) do prev, x
            n = 0.5 * prev + x
            (n, n)
        end
        sum(h)
    end
    out = sum(ends)
end
# A block is a view even when the target has split the packed input into rows.
signed_first(v::Vector) = -v[1]
signed_first(v::AbstractVector) = v[1]
@kernel block_helper(z, offsets, dims, pick) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    out = plate(views) do v
        signed_first(v) - signed_first(copy(v))
    end
end
@kernel block_sum(z, offsets, dims, pick) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    out = plate(views) do v
        sum(v .* 2.0)
    end
end
# A scalar of each cell, a shared one, and data of the same lengths.
@kernel block_residuals(z, offsets, dims, pick, s::V, a::Float64, y::Vector{V}) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    out = plate(views, s, y) do v, scale, obs
        sum(((obs .- a) .- scale .* exp.(v)) .^ 2)
    end
end
@kernel block_entries(z, offsets, dims, pick, s::V) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    out = plate(views, s) do v, scale
        v ./ scale
    end
end
# The inner plate iterates integers of the cell beside its block.
@kernel block_counts(z, offsets, dims, pick, y::Vector{Vector{Int}}) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    out = plate(views, y) do v, counts
        s = plate(counts, v) do n, eta
            n * eta - exp(eta)
        end
        sum(s)
    end
end

# Whole blocks, and an operation on them, in another order.
@kernel ordered_blocks(z, offsets, dims, pick, s::V, i::Vector{Int}) = begin
    blocks = ranges(offsets)
    views = plate(pick) do j
        block(view(z, blocks[j]), dims[j])
    end
    scaled = plate(views, s) do v, scale
        v .* scale .+ 1.0
    end
    a = views[i]
    b = scaled[i]
    out = plate(a, b) do u, v
        sum(u .* v)
    end
end

@testset "Whole blocks in another order" begin
    data(lengths, pick, i) = (z=sin.(1.0:sum(lengths)), offsets=[0; cumsum(lengths)],
                              dims=[(n,) for n in lengths], pick, s=collect(0.5 .* (1.0:length(pick))), i)
    checked(d) = (src = emit(ordered_blocks, d); julia = native(ordered_blocks, d);
                  @test src.dims == size(julia);
                  @test evaluate(src, (; d..., dims=first.(d.dims))) ≈ julia; src)
    src = checked(data([3, 3], [1, 2], [2, 1]))
    # Blocks of one length can repeat, in the selection and in the order.
    for (pick, i) in (([1, 2], [1, 2]), ([2, 2, 1], [3, 1, 1]), ([2, 1], [2]))
        @test checked(data([3, 3], pick, i)).text == src.text
    end
    # Blocks of different lengths are each taken once.
    @test checked(data([2, 4, 1], [2, 3, 1], [3, 1, 2])).text == src.text
    @test_throws ArgumentError emit(ordered_blocks, data([2, 4], [1, 2], [2, 2]))
    @test_throws "outside the cells" emit(ordered_blocks, data([3, 3], [1, 2], [3, 1]))
end

@testset "A cell uses its own block of a packed vector" begin
    blocks(lengths, pick) = (z=sin.(1.0:sum(lengths)), offsets=[0; cumsum(lengths)],
                             dims=[(n,) for n in lengths], pick)
    shapes(d) = (; d..., dims=first.(d.dims))
    function check_blocks(k, d)
        src, julia = emit(k, d), flat(native(k, d))
        @test src.dims == size(julia)
        @test flat(evaluate(src, map(given, shapes(d)))) ≈ julia
        src
    end
    for k in (block_scan, block_sum, block_helper)
        src = check_blocks(k, blocks([3, 3], [1, 2]))
        @test !occursin("cumsum(", src.text)
        # Any choice of equal blocks, of any length, has the same text.
        for d in (blocks([3, 3], [2, 1]), blocks([3, 3, 3], [3, 3, 1, 2]), blocks([1, 1], [2, 2]),
                  blocks([4, 4, 4], [2]))
            @test check_blocks(k, d).text == src.text
        end
    end
    # Blocks of unequal length, each used once, have that text too.
    for d in (blocks([2, 3], [1, 2]), blocks([1, 4, 2], [3, 1, 2]))
        @test check_blocks(block_sum, d).text == emit(block_sum, blocks([3, 3], [1, 2])).text
    end
    @test_throws "equal nonempty length" emit(block_scan, blocks([2, 3], [1, 2]))
    for (lengths, pick) in (([3, 3], [2, 1]), ([2, 3], [2, 1]))
        d = blocks(lengths, pick)
        check_blocks(block_entries, (; d..., s=[0.5, 2.0]))
        y = [cos.(1.0:n) for n in lengths[pick]]
        check_blocks(block_residuals, (; d..., s=[0.5, 2.0], a=0.3, y))
    end
    # A data vector of the same lengths supplies a size that the blocks do not.
    repeated = blocks([2, 3], [2, 2, 1])
    check_blocks(block_residuals, (; repeated..., s=[0.5, 2.0, 1.0], a=0.3,
                                   y=[cos.(1.0:n) for n in (3, 3, 2)]))
    src = check_blocks(block_counts, (; repeated..., y=[[1, 0, 2], [3, 1, 0], [2, 2]]))
    @test check_blocks(block_counts, (; blocks([1, 4], [2, 1])..., y=[[1, 0, 2, 5], [3]])).text == src.text
    # FlatPPL fixes array sizes before it sees which blocks are selected.
    @test_throws "does not follow from an array size" emit(block_sum, repeated)
    @test_throws "empty block" emit(block_sum, blocks([0, 3], [1, 2]))
end

@kernel first_entry(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(1:1) do e
            (v[e] - a)^2
        end
        sum(s)
    end
end
@kernel first_computed(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        c = v .- a
        s = plate(1:1) do e
            c[e]^2
        end
        sum(s)
    end
end
# Two entries of each group beside a number of the group.
@kernel leading_pair(a::V, y::Vector{V}) = begin
    out = plate(a, y) do m, v
        c = v .* 2.0
        s = plate(1:2) do e
            m * c[e] + v[3-e]
        end
        sum(s)
    end
end
# The inner plate iterates the data and reads another vector by position.
@kernel by_position(a::Float64, y::Vector{V}, at::Vector{Vector{Int}}) = begin
    out = plate(y, at) do v, rows
        s = plate(v, rows) do x, j
            x * exp(a * v[j])
        end
        sum(s)
    end
end
@kernel at_positions(a::Float64, y::Vector{V}, at::Vector{Vector{Int}}) = begin
    out = plate(y, at) do v, rows
        c = v .- a
        s = plate(rows) do j
            c[j]^2 + v[j]
        end
        sum(s)
    end
end

# A condition decides whether a position is read.
@kernel in_condition(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        c = v .* a
        s = plate(1:2) do e
            before = e > 1 ? c[e-1] : 0.0
            v[e] > 0 ? log(v[e]) + before : before
        end
        sum(s)
    end
end
# The inner plate iterates one vector of its group and captures another.
@kernel scaled_by_first(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        c = v .* a
        s = plate(v) do x
            x * c[1]
        end
        sum(s)
    end
end
# The range of the inner plate depends on the group.
@kernel steps_of(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(2:length(v)) do e
            (v[e] - a * v[e-1])^2
        end
        sum(s)
    end
end
# Each cell of the inner plate needs the whole vector.
@kernel centred(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        c = v .* a
        s = plate(1:2) do e
            c[e] - sum(c)
        end
        sum(s)
    end
end

@testset "An inner plate reads its group's vector by position" begin
    y = [[0.3, -0.5, 0.2], [0.1, 0.4]]
    for k in (first_entry, first_computed)
        src = check(k, (; a=0.5, y))
        for other in ([[0.7]], [[0.7, 0.1], [0.2], [0.3, 0.4, 0.5]])
            @test check(k, (; a=0.5, y=other)).text == src.text
        end
        @test_throws "outside a vector of the outer cell" emit(k, (; a=0.5, y=[[0.3], Float64[]]))
    end
    src = check(leading_pair, (; a=[0.5, -1.0], y))
    @test check(leading_pair, (; a=[0.5, -1.0, 2.0], y=[y; [[0.6, 0.9]]])).text == src.text
    @test_throws "outside a vector of the outer cell" emit(leading_pair, (; a=[0.5, -1.0], y=[[0.3], [0.1, 0.4]]))
    src = check(in_condition, (; a=0.5, y))
    @test check(in_condition, (; a=0.5, y=[[-0.3, 0.5], [0.1, -0.4], [0.2, 0.3]])).text == src.text
    src = check(scaled_by_first, (; a=0.5, y))
    # A group without entries reads no position.
    for other in ([[0.7, 0.1], Float64[]], [Float64[], [0.7, 0.1], Float64[], [0.3]])
        @test check(scaled_by_first, (; a=0.5, y=other)).text == src.text
    end
    src = check(steps_of, (; a=0.5, y))
    @test check(steps_of, (; a=0.5, y=[[0.3, -0.5], [0.1, 0.4], [0.7, 0.1]])).text == src.text
    # These cells are functions of their vectors, which need one length.
    src = check(centred, (; a=0.5, y=[[0.3, -0.5, 0.2], [0.1, 0.4, 0.6]]))
    @test check(centred, (; a=0.5, y=[[0.3, -0.5], [0.1, 0.4], [0.7, 0.1]])).text == src.text
    @test_throws "equal nonempty" emit(centred, (; a=0.5, y))
    src = check(by_position, (; a=0.5, y, at=[[3, 1, 1], [2, 2]]))
    @test check(by_position, (; a=0.5, y=[[0.7, 0.1]], at=[[1, 2]])).text == src.text
    # An index vector alone, which can be longer than the vector it reads.
    src = check(at_positions, (; a=0.5, y, at=[[3, 1, 1, 2], [2]]))
    # A group can read no position.
    for (y, at) in (([[0.7, 0.1]], [[1, 2]]), ([[0.7, 0.1], [0.2], [0.3]], [Int[], [1, 1], Int[]]))
        @test check(at_positions, (; a=0.5, y, at)).text == src.text
    end
    @test_throws "outside a vector of the outer cell" emit(at_positions, (; a=0.5, y, at=[[3], [3]]))
    @test_throws "unaligned ragged inputs" emit(by_position, (; a=0.5, y, at=[[3, 1], [2, 2]]))
    @test_throws "outside a vector of the outer cell" emit(by_position, (; a=0.5, y, at=[[3, 1, 1], [2, 3]]))
end

# These inner plates read a vector, a tuple, a number or a length of their group.
@kernel nested_reads(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(1:2) do e
            t = plate(1:4) do f
                v[f] * a
            end
            sum(t) * e
        end
        sum(s)
    end
end
@kernel pair_of_group(r::V) = begin
    out = plate(r) do g
        p = (2.0 * g, 1.0)
        s = plate(1:2) do e
            e * p[1] + p[2]
        end
        sum(s)
    end
end
@kernel flags_and_number(r::V, d::Matrix{Float64}) = begin
    rows = 1:size(d, 1)
    same = rows .== transpose(rows)
    out = plate(r) do g
        K = plate(same, d) do f, x
            f ? g : x * g
        end
        sum(K)
    end
end
@kernel integer_lengths(a::Float64, n::Vector{Vector{Int}}) = begin
    out = plate(n) do v
        s = plate(1:2) do e
            e * length(v) * a
        end
        sum(s)
    end
end

@testset "An inner plate does not take the groups for its own entries" begin
    # With as many groups as entries in the inner plate, sizes show no mix-up.
    for groups in (1, 2, 4)
        r = sin.(1.0:groups)
        check(nested_reads, (; a=0.5, y=[sin.((1.0:4) .+ 10c) for c in 1:groups]))
        check(pair_of_group, (; r))
        check(flags_and_number, (; r, d=[0.0 0.3; 0.7 0.0]))
    end
    @test_throws "equal nonempty" emit(nested_reads, (; a=0.5, y=[sin.(1.0:5), cos.(1.0:4)]))
    @test_throws "shared inner plate operand" emit(integer_lengths, (; a=0.5, n=[[2, 1, 3], [1, 2]]))
end
end

module OneContext
using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate, scan

# With inference off, Julia can record only `Any` for `ctx` even if its type
# changes. Observe the actual argument while translating each scan step.
const context_types = Set{DataType}()
observe(x) = x
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(observe), args)
    push!(context_types, typeof(ctx))
    only(args)
end

@kernel cells(a, z) = begin
    y = plate(a) do u
        scan(z; init=u) do s, x
            h = observe(s + x)
            (h, h)
        end
    end
end
@kernel lags(z, w) = begin
    n = length(w)
    y = scan(z, eachindex(z); init=0.0, history=w) do s, x, t, earlier
        h = observe(earlier[n + t - 1] + x)
        (s + h, h)
    end
end

@testset "The emitter uses one context type across plate cells and history scans" begin
    F = ReactiveKernelsFlatPPL._FlatPPL
    for (kernel, inputs) in ((cells, (a=[1.0, 2.0], z=[0.5, 0.25])),
                             (lags, (z=[0.5, 0.25], w=[1.0, 2.0])))
        empty!(context_types)
        RK.flatppl_source(kernel, inputs)
        @test context_types == Set([F.Context])
    end
    # Also catch extra concrete specializations from earlier emissions in
    # this file. `gather` can run without a context.
    unexpected = Dict{DataType,Set{String}}()
    for name in names(F; all=true)
        isdefined(F, name) && getfield(F, name) isa Function || continue
        for m in methods(getfield(F, name))
            i = findfirst(==(:ctx), Base.method_argnames(m))
            i === nothing && continue
            for mi in Base.specializations(m)
                mi === nothing && continue
                T = Base.unwrap_unionall(mi.specTypes).parameters[i]
                isconcretetype(T) && T ∉ (F.Context, Nothing) &&
                    push!(get!(Set{String}, unexpected, T), "$name:$(m.line)")
            end
        end
    end
    @test isempty(unexpected)
end
end

module FlatPPLComprehensionTests

using Test
import ReactiveKernels as RK, ReactiveKernelsFlatPPL as F
import SpecialFunctions, LogExpFunctions, LinearAlgebra
using ReactiveKernels: plate
using ..FlatPPLValues: evaluate

# A runtime definition records the function and captures of the generator.
const scaled = RK.KernelSpec(:(function scale(values, y, weights, n)
    out = plate(eachindex(y)) do i
        selected = [values[j] * i for j in 1:n]
        sum(weights .* selected)
    end
end); mod=@__MODULE__)

const ordered = RK.KernelSpec(:(function select(values, y, weights, order)
    out = plate(eachindex(y)) do i
        selected = [values[j][i] for j in order]
        sum(weights .* selected)
    end
end); mod=@__MODULE__)

# An application can choose which element to read, including the first
# element for a singleton. Select the index before reading the vector.
at(x::Float64, i) = x
at(x::Vector{Float64}, i) = x[length(x) == 1 ? 1 : i]
function F.translate_call(ctx, ::typeof(at), args)
    x, i = args
    x isa F.Operand && x.element === Float64 && return x
    n = F.call(ctx, length, (x,))
    one = F.input_operand("1", 1)
    j = F.call(ctx, ifelse, (F.call(ctx, ==, (n, one)), one, i))
    F.call(ctx, getindex, (x, j))
end
const gathered = RK.KernelSpec(:(function gather(values, y, weights, n)
    out = plate(eachindex(y)) do i
        selected = [read_one(values[j], i) for j in 1:n]
        sum(weights .* selected)
    end
end); mod=@__MODULE__, bindings=(; read_one=at))

emit(k, d) = RK.flatppl_source(k, d; want=:out)
function check(k, d)
    src = emit(k, d)
    native = RK.prepare(k; want=:out)(values(d)...)
    data = d.values isa Vector{Float64} ? d : (; d..., values=RK.flatppl_segments(d.values))
    @test src.dims == size(native)
    @test evaluate(src, data) ≈ native
    src.text
end

@testset "A comprehension reads the outer cell and each shared vector in order" begin
    d = (; values=[1.0, -0.5], y=zeros(3), weights=[0.3, 0.8], n=2)
    s = check(scaled, d)
    @test check(scaled, (; values=[0.8], y=zeros(1), weights=[1.0], n=1)) == s
    check(gathered, d)
    a, b = [0.2, 0.5, 0.7], [-0.5]
    text = check(gathered, (; d..., values=[a, b]))
    for xs in ([b, a], [a, reverse(a)], [a, [a; 2.0]], [b, [1.0]])
        @test check(gathered, (; d..., values=xs)) == text
    end
    more = (; values=[b, a, reverse(a)], y=zeros(2), weights=[0.8, 0.3, -0.1], n=3)
    @test check(gathered, more) == text
    @test_throws "index outside" emit(gathered, (; d..., values=[a, a[1:2]]))
    @test_throws "index outside" emit(gathered, (; d..., values=[a, Float64[]]))
    @test_throws "index outside" emit(gathered, (; d..., values=[a, b], n=3))
    @test_throws ArgumentError emit(gathered, (; d..., values=[a, b], weights=ones(3)))
end

@testset "The member order can repeat a vector and omit another" begin
    data = (; values=[[1.0, 3.0], [4.0], [7.0, 9.0, -2.0]], y=zeros(2),
              weights=[0.1, 0.2, 0.4], order=[3, 1, 3])
    text = check(ordered, data)
    @test check(ordered, (; data..., order=[1, 1, 1])) == text
    @test_throws "index outside" emit(ordered, (; data..., order=[1, 2, 3]))
end

end

# Series of different lengths: steps through each of them, and whole series in
# another order or joined with others.
module FlatPPLSeriesTests

using Test
import ReactiveKernels as RK
import SpecialFunctions, LogExpFunctions, LinearAlgebra
using ReactiveKernels: @kernel, plate

using ..FlatPPLValues: evaluate

const V = Vector{Float64}
const VI = Vector{Int}
emit(k, d) = RK.flatppl_source(k, d; want=:out)
const PREPARED = IdDict{Any,Any}()
native(k, d) = get!(() -> RK.prepare(k; want=:out), PREPARED, k)(values(d)...)
given(x) = x isa Union{Vector{V},Vector{VI}} ? RK.flatppl_segments(x) : x
flat(x) = x isa AbstractVector{<:AbstractVector} ? reduce(vcat, x) : x
# The written text has Julia's value, in the order of the series.
function check(k, d)
    src, julia = emit(k, d), flat(native(k, d))
    @test src.dims == size(julia)
    @test flat(evaluate(src, map(given, d))) ≈ julia
    src
end
# Series with these lengths, whose entries all differ.
series(lengths...) = [sin.((1.0:n) .+ 10i) for (i, n) in enumerate(lengths)]
counts(lengths...) = [mod.((1:n) .* (i + 1), 5) for (i, n) in enumerate(lengths)]

@kernel steps(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(1:length(v)) do t
            -0.5 * (v[t] - a)^2
        end
        sum(s)
    end
end
@kernel each_step(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(eachindex(v)) do t
            v[t] * exp(a * t)
        end
        sum(s)
    end
end
# A step reads its own series, another one, and a number of the group.
@kernel two_series(b::V, y::Vector{V}, z::Vector{V}) = begin
    out = plate(b, y, z) do m, v, w
        c = w .* m
        s = plate(1:length(v)) do t
            before = t > 1 ? c[t-1] : m
            v[t] * before
        end
        sum(s)
    end
end
@kernel regression(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(2:length(v)) do t
            (v[t] - a * v[t-1])^2
        end
        sum(s)
    end
end
# The entries themselves, joined.
@kernel residuals(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        plate(2:length(v)) do t
            v[t] - a * v[t-1] * t
        end
    end
end
@kernel count_steps(a::Float64, n::Vector{VI}, y::Vector{V}) = begin
    out = plate(n, y) do k, v
        s = plate(1:length(k), k) do t, c
            c * exp(a * v[t])
        end
        sum(s)
    end
end
@kernel each_count(a::Float64, n::Vector{VI}) = begin
    out = plate(n) do k
        s = plate(k) do c
            c * a
        end
        sum(s)
    end
end
# Operations that need the positions, or the steps, as one array.
@kernel weighted_positions(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        at = 1:length(v)
        sum(v .* at) * a
    end
end
@kernel centred_steps(a::Float64, y::Vector{V}) = begin
    out = plate(y) do v
        s = plate(1:length(v)) do t
            a * (v[t] - sum(v))
        end
        sum(s)
    end
end

@testset "An inner plate steps through series of different lengths" begin
    for k in (steps, each_step)
        src = check(k, (; a=0.5, y=series(2, 3)))
        # As many series as steps, one series, and series without a step.
        for y in (series(2, 2), series(3), series(1, 1, 1), series(0, 2, 0, 1), series(4, 1, 3))
            @test check(k, (; a=0.5, y)).text == src.text
        end
    end
    @test occursin("scan(", emit(steps, (; a=0.5, y=series(2, 3))).text)
    src = check(two_series, (; b=[0.5, -1.0], y=series(2, 3), z=reverse.(series(2, 3))))
    for lengths in ((2, 2), (1, 4, 2), (3, 0, 1))
        y = series(lengths...)
        @test check(two_series, (; b=cos.(1.0:length(y)), y, z=map(v -> v .+ 1, y))).text == src.text
    end
    # The third step reads the second entry of the other series.
    @test check(two_series, (; b=[0.5, 1.0], y=series(2, 3), z=series(1, 2))).text == src.text
    @test_throws ArgumentError emit(two_series, (; b=[0.5, 1.0], y=series(2, 3), z=series(1, 1)))
    for k in (regression, residuals)
        src = check(k, (; a=0.5, y=series(2, 3)))
        for y in (series(2, 2), series(5), series(4, 2, 3))
            @test check(k, (; a=0.5, y)).text == src.text
        end
        # The positions come from a scan over all steps, which runs once.
        @test count("_later(", src.text) == 2
        # The number of steps does not follow from array sizes then.
        @test_throws "2:length(v) that is empty" emit(k, (; a=0.5, y=series(1, 3)))
        @test_throws "2:length(v) that is empty" emit(k, (; a=0.5, y=series(0, 3)))
    end
    # Two series of one length at this binding can differ at the next.
    @test emit(count_steps, (; a=0.5, n=counts(1, 2), y=series(3, 2))).text ==
          emit(count_steps, (; a=0.5, n=counts(1, 2), y=series(1, 2))).text
    src = check(count_steps, (; a=0.5, n=counts(2, 3), y=series(2, 3)))
    @test check(count_steps, (; a=0.5, n=counts(1, 0, 4), y=series(1, 0, 4))).text == src.text
    @test check(count_steps, (; a=0.5, n=counts(1, 2), y=series(3, 2))).text == src.text
    @test_throws "outside a vector of the outer cell" emit(count_steps, (; a=0.5, n=counts(2, 3), y=series(3, 2)))
    src = check(each_count, (; a=0.5, n=counts(2, 3)))
    @test check(each_count, (; a=0.5, n=counts(0, 1, 4))).text == src.text
    # FlatPPL has no array without entries.
    for (k, d) in ((steps, (; a=0.5, y=series(0, 0))), (each_count, (; a=0.5, n=counts(0, 0))),
                   (two_series, (; b=[0.5, 1.0], y=series(0, 0), z=series(0, 0))),
                   (count_steps, (; a=0.5, n=counts(0, 0), y=series(0, 0))))
        @test_throws "column of empty cells" emit(k, d)
    end
    # These cells are functions of their series, which need one length.
    for k in (weighted_positions, centred_steps)
        src = check(k, (; a=0.5, y=series(3, 3)))
        @test check(k, (; a=0.5, y=series(2, 2, 2))).text == src.text
        @test_throws ArgumentError emit(k, (; a=0.5, y=series(2, 3)))
    end
end

@kernel reordered(a::Float64, y::Vector{V}, i::VI) = begin
    c = plate(y) do v
        v .* a
    end
    d = c[i]
    out = plate(d) do v
        sum(v .* v)
    end
end
@kernel reordered_data(b::V, y::Vector{V}, i::VI) = begin
    d = y[i]
    out = plate(d, b) do v, m
        sum(log.(v .+ m))
    end
end
@kernel reordered_entries(a::Float64, y::Vector{V}, i::VI) = begin
    c = plate(y) do v
        v .* a
    end
    out = c[i]
end
# The plate iterates the order.
@kernel by_order(b::V, y::Vector{V}, n::Vector{VI}, i::VI) = begin
    c = plate(y) do v
        2.0 .* v
    end
    out = plate(b, i) do m, j
        sum(n[j] .* log.(y[j] .+ m)) + sum(c[j])
    end
end
@kernel lengths_by_order(n::Vector{VI}, i::VI) = begin
    out = plate(i) do j
        length(n[j]) * 1.0
    end
end
# Two orders one after the other, and then steps through the series.
@kernel ordered_twice(a::Float64, y::Vector{V}, i::VI) = begin
    c = plate(y) do v
        v .* a
    end
    d = c[i]
    e = d[i]
    out = plate(e) do v
        s = plate(2:length(v)) do t
            v[t] - v[t-1]
        end
        sum(s)
    end
end

@testset "Whole series in another order" begin
    ns(y) = [mod.(1:length(v), 3) for v in y]
    for k in (reordered, reordered_data, reordered_entries, by_order, ordered_twice)
        inputs(y, i) = (; a=0.5, b=collect(1.5 .+ (1.0:length(y))), y, n=ns(y), i)
        data(y, i) = NamedTuple{Tuple(k.have_names)}(inputs(y, i))
        src = check(k, data(series(2, 3), [2, 1]))
        for (y, i) in ((series(2, 2), [2, 1]), (series(2, 4, 3), [3, 1, 2]), (series(2, 4, 3), [1, 3, 2]))
            @test check(k, data(y, i)).text == src.text
        end
        # The scan that orders the entries runs once for each order.
        @test 2 <= count("_ordered(", src.text) <= 3
        # The order that changes nothing is one of them.
        @test check(k, data(series(2, 3), [1, 2])).text == src.text
        for i in ([1, 1], [2, 2])
            @test_throws "take each of them once" emit(k, data(series(2, 3), i))
        end
        @test_throws ArgumentError emit(k, data(series(2, 3), [0, 1]))
        @test_throws ArgumentError emit(k, data(series(2, 3), [3, 1]))
    end
    # A series without entries keeps its place in the order.
    for k in (reordered, reordered_data, by_order)
        inputs(y, i) = (; a=0.5, b=collect(1.5 .+ (1.0:length(y))), y, n=ns(y), i)
        data(y, i) = NamedTuple{Tuple(k.have_names)}(inputs(y, i))
        src = emit(k, data(series(2, 3), [2, 1]))
        for (y, i) in ((series(0, 3), [2, 1]), (series(2, 0, 1), [2, 3, 1]), (series(0, 0, 2, 0), [4, 3, 2, 1]))
            @test check(k, data(y, i)).text == src.text
        end
    end
    src = check(lengths_by_order, (; n=counts(2, 0, 3), i=[3, 1, 2]))
    @test check(lengths_by_order, (; n=counts(1, 2), i=[2, 1])).text == src.text
    @test_throws "take each of them once" emit(reordered, (; a=0.5, y=series(2, 3), i=[2]))
    @test_throws "take each of them once" emit(reordered, (; a=0.5, y=series(2, 3), i=[2, 1, 2]))
end

@kernel joined(a::V, y::Vector{V}) = begin
    c = plate(y) do v
        v .* a[1]
    end
    d = plate(y) do v
        v .* a[2]
    end
    e = vcat(c, d)
    out = plate(e) do v
        sum(v .* v)
    end
end
# Data beside computed series, with a number for each of all series.
@kernel joined_data(a::Float64, b::V, y::Vector{V}, z::Vector{V}) = begin
    c = plate(z) do v
        exp.(v .* a)
    end
    e = vcat(y, c, z)
    out = plate(e, b) do v, m
        sum(log.(v .+ m))
    end
end
@kernel joined_entries(a::Float64, y::Vector{V}, z::Vector{V}) = begin
    c = plate(z) do v
        v .* a
    end
    out = vcat(y, c)
end
@kernel joined_counts(b::V, n::Vector{VI}, m::Vector{VI}) = begin
    e = vcat(n, m)
    out = plate(e, b) do k, x
        sum(k .* x) + length(k)
    end
end
# Joined series with an entry of their own, then in another order.
@kernel joined_then_ordered(b::V, y::Vector{V}, z::Vector{V}, i::VI) = begin
    c = plate(y, b) do v, m
        vcat(m, v)
    end
    d = plate(z, b) do v, m
        vcat(v .* m, m)
    end
    e = vcat(c, d)
    f = e[i]
    out = plate(f) do v
        s = plate(1:length(v)) do t
            v[t] * t
        end
        sum(s)
    end
end
@kernel joined_singletons(a::V, y::Vector{V}) = begin
    c = vcat.(a)
    d = plate(y) do v
        v .+ 0.4
    end
    e = vcat(c, d)
    out = plate(e) do v
        sum(v)
    end
end
@kernel joined_pairs(a::V, y::Vector{V}, i::VI) = begin
    c = vcat.(a, 1 .- a)
    e = vcat(y, c)
    f = e[i]
    out = plate(f) do v
        sum(v .* v)
    end
end
@kernel joined_rows(a::V, b::V) = begin
    c = vcat.(a, 1 .- a)
    d = vcat.(b)
    out = vcat(c, d)
end
@kernel joined_with_numbers(b::V, y::Vector{V}) = begin
    e = vcat(y, [b])
    out = plate(e) do v
        sum(v)
    end
end

@testset "Series of several columns joined" begin
    src = check(joined, (; a=[0.1, 0.7], y=series(2, 3)))
    for y in (series(2, 2), series(4), series(0, 3, 1), series(2, 0))
        @test check(joined, (; a=[0.1, 0.7], y)).text == src.text
    end
    src = check(joined_data, (; a=0.3, b=collect(2.0 .+ (1.0:5)), y=series(3), z=series(2, 1)))
    @test check(joined_data, (; a=0.3, b=collect(2.0 .+ (1.0:7)), y=series(0, 2, 1), z=series(1, 0))).text == src.text
    src = check(joined_entries, (; a=0.3, y=series(3, 1), z=series(2)))
    @test check(joined_entries, (; a=0.3, y=series(1), z=series(2, 2, 4))).text == src.text
    src = check(joined_counts, (; b=[0.5, 1.5, -1.0], n=counts(2, 1), m=counts(3)))
    @test check(joined_counts, (; b=[0.5, 1.5, -1.0], n=counts(0), m=counts(3, 0))).text == src.text
    src = check(joined_then_ordered, (; b=[0.5, 1.5], y=series(2, 3), z=series(1, 4), i=[3, 1, 4, 2]))
    @test check(joined_then_ordered, (; b=[0.5], y=series(2), z=series(2), i=[2, 1])).text == src.text
    @test_throws ArgumentError emit(joined_with_numbers, (; b=[0.5], y=series(2)))
end

@testset "Join computed rows to other columns" begin
    data = (; a=[0.1, 0.2], y=[[1.0, 2.0, 3.0], [4.0]])
    src = check(joined_singletons, data)
    @test native(joined_singletons, data) ≈ [0.1, 0.2, 7.2, 4.4]
    @test check(joined_singletons, (; a=[0.6], y=series(0, 2, 4))).text == src.text
    src = check(joined_pairs, (; data..., i=[3, 1, 4, 2]))
    @test check(joined_pairs, (; a=[0.6], y=series(2, 0), i=[2, 3, 1])).text == src.text
    src = check(joined_rows, (; a=[0.1, 0.2], b=[0.5]))
    @test check(joined_rows, (; a=[0.6], b=[0.4, 0.3, 0.7])).text == src.text
end

end

module FlatPPLSlopes
import LogExpFunctions
using LogExpFunctions: logsumexp

# A number with a slope. FlatPPL's reverse mode multiplies the derivative of an
# arm that is not selected by zero, which leaves NaN if that derivative is not
# finite. Here ifelse does the same.
struct Slope <: Real
    value::Float64
    slope::Float64
end
Slope(x::Real) = Slope(x, 0.0)
Slope(x::Slope) = x
Base.promote_rule(::Type{Slope}, ::Type{<:Real}) = Slope
Base.convert(::Type{Slope}, x::Real) = Slope(x)
Base.:+(a::Slope, b::Slope) = Slope(a.value + b.value, a.slope + b.slope)
Base.:-(a::Slope, b::Slope) = Slope(a.value - b.value, a.slope - b.slope)
Base.:*(a::Slope, b::Slope) = Slope(a.value * b.value, a.slope * b.value + a.value * b.slope)
Base.:/(a::Slope, b::Slope) = Slope(a.value / b.value, (a.slope - a.value / b.value * b.slope) / b.value)
Base.:-(a::Slope) = Slope(-a.value, -a.slope)
Base.exp(a::Slope) = Slope(exp(a.value), exp(a.value) * a.slope)
Base.sqrt(a::Slope) = Slope(sqrt(a.value), a.slope / (2 * sqrt(a.value)))
Base.log(a::Slope) = Slope(log(a.value), a.slope / a.value)
Base.:<(a::Slope, b::Slope) = a.value < b.value
Base.:<=(a::Slope, b::Slope) = a.value <= b.value
Base.iszero(a::Slope) = iszero(a.value)
Base.isfinite(a::Slope) = isfinite(a.value)
Base.ifelse(c::Bool, a::Slope, b::Slope) = Slope(ifelse(c, a.value, b.value), c * a.slope + !c * b.slope)
Base.ifelse(c::Bool, a::Slope, b::Real) = ifelse(c, a, Slope(b))
Base.ifelse(c::Bool, a::Real, b::Slope) = ifelse(c, Slope(a), b)
function LogExpFunctions.logsumexp(x::AbstractVector{Slope})
    values = [a.value for a in x]
    total = logsumexp(values)
    share = isfinite(total) ? exp.(values .- total) : zero(values)
    Slope(total, sum(share .* [a.slope for a in x]))
end
end

module FlatPPLXlogyTests
using Test
using ReactiveKernels: @kernel, plate, flatppl_source, flatppl_segments, prepare
import ReactiveKernelsFlatPPL
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
using LogExpFunctions: xlogy
using ..FlatPPLValues: target
using ..FlatPPLSlopes: Slope

@kernel product(x, y) = z = xlogy(x, y)
@kernel separate(x, y) = z = plate(x, y) do a, b
    a >= 0 ? xlogy(a, b) : a
end
@kernel shared(x, a, b) = z = plate(x) do v
    v > 0 ? xlogy(a, b) : v
end
@kernel grouped(x, y) = z = plate(x, y) do row, b
    a = sum(row)
    a >= 0 ? xlogy(a, b) : a
end

@testset "The zero multiplier keeps the slope of xlogy" begin
    f = target(flatppl_source(product, (; x=1.0, y=2.0)))
    for x in (0.0, -0.0), y in (0.0, 0.25, 1.0, 2.0, Inf)
        z = f((; x=Slope(x, 1.0), y))
        @test isequal(z.value, xlogy(x, y))
        @test z.slope == log(y)
    end
    @test isnan(f((; x=0.0, y=NaN)))
    @test isequal(f((; x=-1.0, y=1.0)), xlogy(-1.0, 1.0))
    for x in (-1.0, 1.0)
        @test f((; x, y=0.0)) == xlogy(x, 0.0)
    end
end

@testset "A beta shape of one at either end of the interval" begin
    for pars in ((; a=1.0, b=2.0), (; a=3.0, b=1.0), (; logit_mu=0.0, precision=2.0))
        d = (; x=0.0, pars...)
        have = keys(d)
        f = target(flatppl_source(Laws.beta.logpdf, d; have, want=:logpdf))
        ref = prepare(Laws.beta.logpdf; have, want=:logpdf)
        for x in (0.0, 0.4, 1.0)
            @test f((; x, pars...)) ≈ ref(x, pars...) atol=1e-12
        end
    end
end

@testset "A plate guards both operands of xlogy" begin
    d = (; x=[0.0, -1.0, 2.0], y=[0.0, -2.0, 0.5])
    src = flatppl_source(separate, d)
    @test target(src)(d) == [0.0, -1.0, 2.0 * log(0.5)]
    @test src.text == flatppl_source(separate, (; x=ones(301), y=ones(301))).text
    g = target(flatppl_source(shared, (; x=d.x, a=0.0, b=0.0)))
    @test g((; x=d.x, a=0.0, b=0.0)) == [0.0, -1.0, 0.0]
    unused = g((; x=[0.0, -1.0, -2.0], a=Slope(0.0, 1.0), b=0.0))
    @test all(z -> iszero(z.slope), unused)
    rows = [Float64[], [-1.0], [1.5, 0.5]]
    cells = target(flatppl_source(grouped, (; x=rows, y=d.y)))
    @test cells((; x=flatppl_segments(rows), y=d.y)) == prepare(grouped)(rows, d.y)
end
end

module FlatPPLVectorScanTests

using Test
import ReactiveKernels as RK
import SpecialFunctions, LogExpFunctions, LinearAlgebra
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
using ReactiveKernels: @kernel, plate, scan
using LogExpFunctions: logsumexp
using ..FlatPPLSlopes: Slope

using ..FlatPPLValues: evaluate, target

const V = Vector{Float64}
const M = Matrix{Float64}
emit(k, d) = RK.flatppl_source(k, d; want=:out)
const PREPARED = IdDict{Any,Any}()
native(k, d) = get!(() -> RK.prepare(k; want=:out), PREPARED, k)(values(d)...)
function check(k, d)
    src, julia = emit(k, d), native(k, d)
    @test src.dims == size(julia)
    @test evaluate(src, d) ≈ julia
    src
end
# The text of a kernel serves every size.
function same_text(k, first, others...)
    src = check(k, first)
    for d in others
        @test check(k, d).text == src.text
    end
    src
end

# The library's laws of a hidden Markov model.
@kernel law(E::M, A::M, p::V) = begin
    out = Laws.hmm_logdensity(E, A, p)
end
@kernel log_law(E::M, A::M, p::V) = begin
    out = Laws.hmm_log_weights_logdensity(E, log.(A), log.(p))
end

@kernel paths(y::Vector{V}, mu::V, A::M, p::V) = begin
    out = plate(y) do v
        E = -0.5 .* (v .- transpose(mu)) .^ 2
        Laws.hmm_logdensity(E, A, p)
    end
end
@kernel flat_paths(y::Vector{V}, mu::V, A::M, p::V) = begin
    out = plate(y) do v
        m = length(v)
        k = length(p)
        w = plate(1:(m * k)) do j
            t = (j - 1) % m + 1
            q = (j - 1) ÷ m + 1
            -0.5 * (v[t] - mu[q])^2
        end
        E = reshape(w, m, k)
        Laws.hmm_logdensity(E, A, p)
    end
end
@kernel logpaths(y::Vector{V}, mu::V, A::M, p::V) = begin
    out = plate(y) do v
        E = -0.5 .* (v .- transpose(mu)) .^ 2
        Laws.hmm_log_weights_logdensity(E, A, p)
    end
end
@kernel two_paths(y::Vector{V}, mu::V, A::M, p::V) = begin
    out = plate(y) do v
        a = -0.5 .* abs2.(v .- mu[1])
        b = -0.5 .* abs2.(v .- mu[2])
        Laws.hmm_logdensity(hcat(a, b), A, p)
    end
end
function groups(lengths, k, zero, in_logs)
    y = [sin.(1.0:n) .+ i / 5 for (i, n) in enumerate(lengths)]
    mu = collect(1:k) ./ k
    A = [1.0 + i + j^2 for i in 1:k, j in 1:k]
    zero && k > 1 && (A[1, 2] = 0.0)
    A ./= sum(A; dims=2)
    p = fill(1.0 / k, k)
    in_logs ? (; y, mu, A=log.(A), p=log.(p)) : (; y, mu, A, p)
end
@testset "A hidden Markov law starts afresh for each series" begin
    for k in (paths, flat_paths, logpaths, two_paths)
        texts = String[]
        for (lens, states) in (([1], 1), ([2, 2, 2], 2), ([3, 1, 2], 3), ([1, 4], 2)), zero in (false, true)
            k === two_paths && states != 2 && continue
            d = groups(lens, states, zero, k === logpaths)
            src = emit(k, d)
            result = evaluate(src, (; d..., y=RK.flatppl_segments(d.y)))
            @test src.dims == (length(lens),)
            @test result ≈ native(k, d)
            push!(texts, src.text)
        end
        @test allequal(texts)
    end
    d = groups([4, 8], 2, false, false)
    src = emit(flat_paths, d)
    @test evaluate(src, (; d..., y=RK.flatppl_segments(d.y))) ≈ native(paths, d)
    @test src.text == emit(flat_paths, groups([1, 3, 2], 3, false, false)).text
    @test_throws ArgumentError emit(flat_paths, (; d..., mu=[0.0]))
    @test_throws ArgumentError emit(flat_paths, (; d..., y=[Float64[], [1.0]]))
    d = groups([2, 3], 2, false, false)
    @test_throws ArgumentError emit(paths, (; d..., A=ones(3, 2)))
    @test_throws ArgumentError emit(paths, (; d..., mu=[1., 2., 3.]))
    @test_throws ArgumentError emit(paths, (; d..., y=[Float64[], [1.0]]))
end

# The recursion as a model writes it: the first entry starts it, and a step
# returns the weights of the states and their sum.
@kernel own_law(y::V, mu::V, logA::M, logp::V) = begin
    first_weights = logp .- 0.5 .* (y[1] .- mu) .^ 2
    n = length(y)
    totals = scan(y[2:n]; init=first_weights) do weights, x
        moved = vec(logsumexp(weights .+ logA; dims=1))
        next = moved .- 0.5 .* (x .- mu) .^ 2
        (next, logsumexp(next))
    end
    out = totals[n - 1]
end
# Each step reads a row, whose third entry scales the moves.
@kernel by_rows(rows::M, logA::M, logp::V) = begin
    totals = scan(eachrow(rows); init=logp) do weights, row
        next = vec(logsumexp(weights .+ row[3] .* logA; dims=1)) .+ row[1] .* logp .- row[2]
        (next, logsumexp(next))
    end
    out = sum(totals)
end
# A row holds the moves and the emissions of its step, one half each.
@kernel by_halves(rows::M, logp::V) = begin
    totals = scan(eachrow(rows); init=logp) do weights, row
        k = length(row) ÷ 2
        next = logsumexp(weights .+ row[1:k]) .+ row[(k + 1):(2 * k)]
        (next, logsumexp(next))
    end
    out = totals
end
@kernel by_columns(columns::M, start::V) = begin
    out = scan(eachcol(columns); init=start) do s, column
        next = 0.5 .* s .+ column
        (next, sum(next .^ 2))
    end
end
@kernel into_rows(m::M) = begin
    out = vec(logsumexp(m; dims=2)) .+ vec(sum(m; dims=2))
end
@kernel into_columns(m::M) = begin
    out = vec(logsumexp(m; dims=1)) .+ vec(sum(m; dims=1))
end

# Without vec both are matrices with one row or one column.
@kernel one_row(m::M) = out = sum(m; dims=1)
@kernel one_column(m::M) = out = sum(m; dims=2)
@kernel one_log_row(m::M) = out = logsumexp(m; dims=1)
@kernel one_log_column(m::M) = out = logsumexp(m; dims=2)
@kernel weighted_rows(m::M, w::V) = out = sum((sum(m; dims=1) * w) .^ 2)

@testset "A scan that carries one number per state" begin
    emissions(T, K) = [-3abs(sin(1.7t + 2.3k)) for t in 1:T, k in 1:K]
    moves(K) = (r = [abs(sin(3i + j)) + 0.05 for i in 1:K, j in 1:K]; r ./ sum(r; dims=2))
    inputs(T, K) = (; E=emissions(T, K), A=moves(K), p=fill(1 / K, K))
    for k in (law, log_law)
        src = same_text(k, inputs(5, 2), inputs(1, 1), inputs(3, 1), inputs(1, 2), inputs(4, 3), inputs(9, 4))
        # One scan over the steps, and none over the states.
        @test count("scan(", src.text) == 1
        # A helper such as _log_max_float() cannot be a FlatPPL function.
        @test !occursin(r"\w+\(\)", src.text)
        # No path enters the first state.
        d = inputs(4, 3)
        d.A[:, 1] .= 0
        @test check(k, d).text == src.text
        @test_throws ArgumentError emit(k, merge(d, (; p=[0.5, 0.5])))
        # Weights that do not depend on the state entered are not repeated.
        @test_throws ArgumentError emit(k, merge(d, (; A=fill(0.5, 3, 1))))
    end
    series(n, K) = (; y=sin.(1.0:n), mu=collect(0.1:0.6:0.6K), logA=log.(moves(K)), logp=fill(-log(K), K))
    @test count("scan(", same_text(own_law, series(5, 2), series(2, 2), series(4, 3), series(3, 1)).text) == 1
    rows(n, K) = (; rows=[sin(i + 2.0j) for i in 1:n, j in 1:3], logA=log.(moves(K)), logp=fill(-log(K), K))
    same_text(by_rows, rows(4, 2), rows(1, 2), rows(3, 3))
    halves(n, K) = (; rows=[sin(i + 2.0j) for i in 1:n, j in 1:2K], logp=fill(-log(K), K))
    same_text(by_halves, halves(4, 2), halves(2, 1), halves(3, 3))
    columns(n, K) = (; columns=[sin(i + 2.0j) for i in 1:K, j in 1:n], start=collect(1.0:K))
    same_text(by_columns, columns(4, 2), columns(1, 3), columns(3, 1))
    for k in (into_rows, into_columns, one_row, one_column, one_log_row, one_log_column)
        same_text(k, (; m=emissions(4, 2)), (; m=emissions(2, 3)), (; m=emissions(1, 1)))
    end
    weighted(n, K) = (; m=emissions(n, K), w=collect(0.5:K))
    same_text(weighted_rows, weighted(4, 2), weighted(2, 3), weighted(1, 1))
end

@testset "The derivative of a hidden Markov law at weights that are zero" begin
    # The law without logarithms, for weights that stay within Float64's range.
    function plain(E, A, p)
        weights = p .* exp.(E[1, :])
        for t in 2:size(E, 1)
            weights = vec(sum(weights .* A; dims=1)) .* exp.(E[t, :])
        end
        log(sum(weights))
    end
    E = [-1.2 -0.4 -2.0; -0.3 -1.9 -0.8; -2.2 -0.6 -1.1; -0.9 -0.7 -0.2]
    forward_only, never_entered = [0.6 0.4 0.0; 0.0 0.5 0.5; 0.0 0.0 1.0], [0.0 0.4 0.6; 0.0 0.5 0.5; 0.0 0.9 0.1]
    for A in (forward_only, never_entered), p in ([1.0, 0.0, 0.0], [0.2, 0.3, 0.5])
        d = (; E, A, p)
        text = target(emit(law, d))
        along(name, direction) = map(keys(d)) do k
            k === name ? Slope.(d[k], direction) : Slope.(d[k])
        end
        # The slope along each entry, zeros included, and along a common factor.
        for name in keys(d), entry in [collect(eachindex(d[name])); 0]
            direction = entry == 0 ? d[name] : [i == entry ? 1.0 : 0.0 for i in reshape(eachindex(d[name]), size(d[name]))]
            x = along(name, direction)
            ours, expected = text(NamedTuple{keys(d)}(x)), plain(x...)
            @test ours.value ≈ expected.value
            @test ours.slope ≈ expected.slope atol=1e-12
        end
    end
    # The weights of the states lie more than exp(745) apart, so some leave
    # Float64's range. The expected slope is a difference in 4096-bit numbers.
    far = [0.0 -800.0 -5.0; -900.0 0.0 -3.0; 0.0 -1.0 -760.0; -2.0 -2.0 -2.0]
    moves = [0.0 0.5 0.5; 0.3 0.0 0.7; 1.0 0.0 0.0]
    almost_lost = [0.0 0.0; -900.0 0.0; 0.0 -700.0; 0.0 -700.0; 0.0 -1.0]
    # A single zero initial or transition weight has slope exp(701) or exp(709).
    # Two zero transitions into one state each have slope exp(710)/2.
    # With unequal starts their slopes can be exp(709) and 1, even if the
    # smaller share on its own would round to zero on the target.
    identity_moves = [1.0 0.0; 0.0 1.0]
    into_first = [1.0 0.0 0.0; 1.0 0.0 0.0; 1.0 0.0 0.0]
    for d in ((; E=far, A=moves, p=[1.0, 0.0, 0.0]), (; E=far, A=moves, p=[1.0, 1e-300, 1.0]),
            (; E=[-701.0 0.0], A=identity_moves, p=[1.0, 0.0]),
            (; E=[0.0 -Inf; -709.0 0.0], A=identity_moves, p=[1.0, 0.0]),
            (; E=[0.0 0.0 -Inf; -710.0 -Inf 0.0], A=into_first, p=[0.5, 0.5, 0.0]),
            (; E=[0.0 -709.0 -Inf; -709.0 -Inf 0.0], A=into_first, p=[0.5, 0.5, 0.0]),
            (; E=almost_lost, A=[1.0 0.0; 0.001 0.999], p=[0.5, 0.5]))
        text = target(emit(law, d))
        setprecision(BigFloat, 4096) do
            exact = map(x -> big.(x), d)
            value, by = plain(exact...), big(10.0)^-600
            for name in keys(d), entry in eachindex(d[name])
                here = reshape(eachindex(d[name]) .== entry, size(d[name]))
                moved = merge(exact, NamedTuple{(name,)}((exact[name] .+ by .* here,)))
                ours = text(map(k -> Slope.(d[k], k === name ? 1.0 .* here : 0.0), NamedTuple{keys(d)}(keys(d))))
                @test ours.value ≈ Float64(value)
                @test ours.slope ≈ Float64((plain(moved...) - value) / by) atol=1e-12 rtol=1e-12
            end
        end
    end
    # Even a slope that overflows must leave the log density intact.
    d = (; E=[-2000.0 0.0], A=identity_moves, p=[1.0, 0.0])
    @test target(emit(law, d))(d) == -2000.0
end

# A carry with fields. The output is one of them, or a value of its own.
@kernel level_and_states(x::V, start::V, a::Float64) = begin
    out = scan(x; init=(; states=start, level=a)) do s, v
        states = 0.5 .* s.states .+ v
        level = s.level + sum(states)
        ((; states, level), level)
    end
end
@kernel own_output(x::V, start::V, a::Float64) = begin
    out = scan(x; init=(; states=start, level=a)) do s, v
        states = 0.5 .* s.states .+ v
        ((; states, level=s.level * a), sum(states) - s.level)
    end
end
@kernel number_and_output(x::V, a::Float64) = begin
    out = scan(x; init=a) do s, v
        (0.5 * s + v, s * v)
    end
end
@kernel state_per_step(x::V, start::V) = begin
    states = scan(x; init=start) do s, v
        next = s .+ v
        (next, next)
    end
    out = sum(states[1])
end
@kernel shrinking(x::V, start::V) = begin
    out = scan(x; init=start) do s, v
        ([v, v], sum(s))
    end
end
@kernel with_start(x::V, start::V) = begin
    out = scan(x; init=start, include_init=true) do s, v
        next = s .+ v
        (next, sum(next))
    end
end

@testset "A scan's carry and its output" begin
    d(n, K) = (; x=sin.(1.0:n), start=collect(1.0:K), a=0.7)
    for k in (level_and_states, own_output)
        same_text(k, d(4, 2), d(1, 2), d(3, 1))
    end
    same_text(number_and_output, (; x=sin.(1.0:4), a=0.7), (; x=[0.3], a=-0.2))
    @test_throws "distinct carry and output" emit(state_per_step, (; x=[0.1, 0.2], start=[1.0, 2.0]))
    @test_throws "length of its carry" emit(shrinking, (; x=[0.1, 0.2], start=[1.0, 2.0, 3.0]))
    @test_throws "include_init" emit(with_start, (; x=[0.1, 0.2], start=[1.0, 2.0]))
end

# One way to compute a value reads the scan's own outputs, which FlatPPL cannot
# do. The other costs more. Julia takes the first, and the text the second.
@kernel two_ways(x::V) = begin
    n = length(x)
    path = scan(1:n; init=0.0, history=0.0) do s, t, earlier
        v = t == 1 ? x[1] : earlier[t-1] + x[t]
        (v, v)
    end
    @recipe out = path[n]
    @recipe (cost = 100) out = sum(x)
end
@kernel only_way(x::V) = begin
    n = length(x)
    path = scan(1:n; init=0.0, history=0.0) do s, t, earlier
        v = t == 1 ? x[1] : earlier[t-1] + x[t]
        (v, v)
    end
    out = path[n]
end

@testset "A graph with another way to compute a value" begin
    @test any(r -> RK.recipe_kind(r) === :scan, RK.plan(two_ways; want=:out).recipes)
    @test check(two_ways, (; x=[0.1, 0.2, 0.4])).text == "kernel(port1) = sum(port1)"
    @test_throws "history=" emit(only_way, (; x=[0.1, 0.2, 0.4]))
end

end

module FlatPPLProductTests

using Test
import ReactiveKernels as RK
import SpecialFunctions, LogExpFunctions, LinearAlgebra
using ReactiveKernels: @kernel, plate, scan

using ..FlatPPLValues: evaluate

const V = Vector{Float64}
const VI = Vector{Int}
emit(k, d) = RK.flatppl_source(k, d; want=:out)
given(x) = x isa Vector{V} ? RK.flatppl_segments(x) : x
flat(x) = x isa AbstractVector{<:AbstractVector} ? reduce(vcat, x) : x
# One text for all inputs, with Julia's value for each.
function check(k, inputs...)
    prepared = RK.prepare(k; want=:out)
    texts = map(inputs) do d
        src, julia = emit(k, d), flat(prepared(values(d)...))
        @test src.dims == size(julia)
        @test flat(evaluate(src, map(given, d))) ≈ julia
        src.text
    end
    @test allequal(texts)
    first(texts)
end

@kernel product(x::V) = begin
    out = prod(x)
end
@kernel squares(x::V, s::Float64) = begin
    out = s * prod(abs2, x)
end
@kernel guarded(x::V, a::Float64) = begin
    out = a > 0.0 ? prod(x) : a
end
@kernel matrix(m::Matrix{Float64}, x::V) = begin
    out = prod(m) + prod(m .* x)
end
@kernel rows(m::Matrix{Float64}) = begin
    out = plate(eachrow(m)) do v
        prod(v)
    end
end
@testset "Products of real numbers" begin
    @test check(product, (; x=[0.7, -1.3, 0.4]), (; x=[0.0, 2.0]), (; x=[3.0])) == "kernel(port1) = prod(port1)"
    check(squares, (; x=[0.7, -1.3], s=0.5), (; x=[2.0], s=0.5))
    check(guarded, (; x=[0.7, -1.3], a=0.4), (; x=[0.7, -1.3], a=-0.4))
    check(matrix, (; m=[0.5 2.0 0.3; 1.0 -0.7 0.9], x=[1.5, 0.5]))
    check(rows, (; m=[0.5 2.0; 1.0 -0.7; 3.0 0.1]))
end

@kernel basis(modes::VI, s::Float64) = begin
    B = prod(modes)
    out = sum(s .* sqrt.(1:B))
end
@kernel one_more(modes::VI, x::Float64) = begin
    w = plate(1:(prod(modes) + 1)) do i
        x * i
    end
    out = sum(w) / prod(modes)
end
@kernel table(modes::VI, x::V) = begin
    w = reshape(x[1:prod(modes)], modes[1], :)
    out = sum(vec(sum(w; dims=1)) .^ 2)
end
@kernel cells(modes::VI, x::V, z::V) = begin
    out = plate(z) do a
        sum(a .* x[1:prod(modes)]) + sum(x[2:(prod(modes) + 1)])
    end
end
@kernel part(modes::VI, x::V) = begin
    out = x[1] * prod(modes[2:3]) + prod(modes .+ 1) + x[prod(modes[2:3])]
end
@testset "A product of integers is a size" begin
    text = check(basis, (; modes=[2, 3], s=0.6), (; modes=[4], s=0.6), (; modes=[2, 2, 2], s=0.6))
    @test occursin("zeros(prod(port1))", text)
    check(one_more, (; modes=[2, 3], x=0.3), (; modes=[2, 2], x=0.3))
    check(table, (; modes=[2, 1, 3], x=collect(1.0:7)), (; modes=[2, 2], x=collect(1.0:4)))
    x = [0.3, 0.4, 0.5, 0.7, 0.9]
    check(cells, (; modes=[1, 2], x, z=[1.0, 2.0]), (; modes=[2, 2], x, z=[1.0, 2.0, 3.0]))
    check(part, (; modes=[7, 1, 2], x=[0.4, 0.7]), (; modes=[7, 2, 2], x=[0.4, 0.7, 0.1, 0.2]))
end

@kernel axis_strides(modes::VI) = begin
    out = plate(1:length(modes)) do j
        prod(modes[1:j-1])
    end
end
@kernel frequencies(modes::VI, width::V) = begin
    rows = plate(1:prod(modes)) do b
        row = plate(1:length(modes)) do j
            mode = div(b - 1, prod(modes[1:j-1])) % modes[j] + 1
            (mode * pi / (2 * width[j]))^2
        end
        row
    end
    out = stack(rows; dims=1)
end
@kernel given_strides(modes::VI, width::V, stride::VI) = begin
    rows = plate(1:prod(modes)) do b
        row = plate(1:length(modes)) do j
            mode = div(b - 1, stride[j]) % modes[j] + 1
            (mode * pi / (2 * width[j]))^2
        end
        row
    end
    out = isempty(rows) ? zeros(0, length(modes)) : stack(rows; dims=1)
end
@kernel remainders(a::VI, b::VI) = out = rem.(a, b)

@testset "Products before each axis and the remainder of an integer quotient" begin
    inputs = ((; modes=[4]), (; modes=[2, 3]), (; modes=[2, 1, 3]))
    text = check(axis_strides, inputs..., (; modes=[-2, 0, 3]))
    @test count("scan(", text) == 1
    @test evaluate(emit(axis_strides, inputs[2]), inputs[2]) == [1, 2]
    @test_throws OverflowError emit(axis_strides, (; modes=[typemax(Int), 2, 1]))
    # The last entry never occurs in a prefix.
    check(axis_strides, (; modes=[typemax(Int), 2]))
    data = map(inputs) do d
        (; d.modes, width=collect(1.0:length(d.modes)) .+ 0.5)
    end
    @test count("scan(", check(frequencies, data...)) == 1
    check(given_strides, map(d -> (; d..., stride=[prod(d.modes[1:j-1]) for j in eachindex(d.modes)]), data)...)
    check(remainders, (; a=[-7, 7, -7, 7, 0], b=[3, -3, -3, 3, 2]), (; a=[6], b=[-3]))
    @test_throws "zero" emit(remainders, (; a=[1, 2], b=[1, 0]))
    @test_throws "empty scan or plate range" emit(frequencies, (; modes=[2, 0], width=[0.7, 0.8]))
end

@kernel stacked_columns(z) = begin
    pieces = plate(axes(z, 2)) do b
        2.0 .* z[:, b]
    end
    out = stack(pieces; dims=2)
end
@kernel stacked_rows(z) = begin
    pieces = plate(axes(z, 2)) do b
        2.0 .* z[:, b]
    end
    out = stack(pieces; dims=1)
end
@kernel column_totals(z) = begin
    out = plate(axes(z, 2)) do b
        sum(2.0 .* z[:, b])
    end
end
@kernel column_products(A, z, indices) = begin
    pieces = plate(indices) do b
        A * z[:, b]
    end
    out = stack(pieces; dims=2)
end
@kernel invalid_stack(a) = out = stack(vcat.(a); dims=3)

@testset "Stack a plate of vectors as rows or columns" begin
    z = [1.0 2.0 3.0; 4.0 5.0 6.0]
    inputs = ((; z), (; z=permutedims(z)), (; z=z[:, 1:1]), (; z=z[1:1, :]))
    @test occursin("colstack(", check(stacked_columns, inputs...))
    @test occursin("rowstack(", check(stacked_rows, inputs...))
    check(column_totals, inputs...)
    @test evaluate(emit(stacked_columns, (; z)), (; z)) == 2 .* z
    @test evaluate(emit(stacked_rows, (; z)), (; z)) == 2 .* transpose(z)
    @test evaluate(emit(column_totals, (; z)), (; z)) == [10, 14, 18]

    A = [1.0 2.0; 0.0 -0.5]
    d = (; A, z, indices=[3, 1, 3])
    check(column_products, d, (; A=permutedims(z), z, indices=[2, 1]))
    @test evaluate(emit(column_products, d), d) == A * z[:, d.indices]
    @test_throws "column index outside" emit(column_products, (; A, z, indices=[2, 4]))
    @test_throws "dims=1 or dims=2" emit(invalid_stack, (; a=[1.0, 2.0]))
end

@kernel prefix_steps(m::Int, x::V, z::V) = begin
    out = scan(z; init=0.0) do c, a
        y = c * a + sum(x[1:m])
        (y, y)
    end
end
@kernel longer_steps(m::Int, x::V, z::V) = begin
    out = scan(z; init=0.0) do c, a
        y = c * a + sum(x[1:(m + 1)])
        (y, y)
    end
end
@kernel product_steps(n::VI, x::V, z::V) = begin
    out = scan(z; init=0.0) do c, a
        y = c * a + sum(x[1:prod(n)])
        (y, y)
    end
end
@kernel varying_steps(ns::VI, x::V) = begin
    out = scan(ns; init=0.0) do c, n
        y = c + sum(x[1:n])
        (y, y)
    end
end
@testset "A range shared by all scan steps" begin
    x, z = [0.3, 0.4, 0.5, 0.9], [1.0, 2.0, 0.4]
    for k in (prefix_steps, longer_steps, product_steps)
        d(m) = k === product_steps ? (; n=m == 2 ? [1, 3] : [m], x, z) : (; m, x, z)
        text = check(k, d(1), d(2), (; d(3)..., z=[0.6]))
        @test count("scan(", text) == 1
        @test occursin("ctx.range", text)
        @test !occursin("zeros(ctx.", text)
        @test_throws "index outside" emit(k, d(5))
    end
    for ns in ([2, 2], [1, 2])
        @test_throws "range size" emit(varying_steps, (; ns, x))
    end
end

@kernel part_size(modes::VI, x::V) = begin
    out = sum(x[1:prod(modes[1:2])])
end
@kernel part_zeros(modes::VI, x::V) = begin
    out = sum(x[1] .+ zeros(prod(modes .+ 1)))
end
@kernel part_rows(modes::VI, x::V) = begin
    w = reshape(x, prod(modes[1:2]), modes[3])
    out = sum(vec(sum(w; dims=2)) .^ 2)
end
@kernel entries(modes::VI, x::V) = begin
    out = sum(x[1:(modes[1] * modes[2])])
end
@kernel cell_size(modes::VI, x::V) = begin
    out = plate(1:2) do i
        sum(x[1:prod(modes .* i)])
    end
end
@testset "FlatPPL does not fix every product when it compiles" begin
    d = (; modes=[2, 1, 3], x=collect(1.0:6))
    for k in (part_size, part_zeros, part_rows)
        @test_throws "an array size from the product of computed integers" emit(k, d)
    end
    check(entries, d)
    @test_throws "prod of integers that a cell computes" emit(cell_size, (; modes=[2, 1], x=collect(1.0:9)))
end

# `modes .* t` has one entry per mode. The scan has as many steps as there are modes.
@kernel positions(modes::VI, x::V) = begin
    path = scan(1:2; init=0.0) do total, t
        y = total + sum(x[modes .* t])
        (y, y)
    end
    out = sum(path)
end
@kernel step_product(modes::VI, x::V) = begin
    path = scan(1:2; init=0.0) do total, t
        y = total + x[prod(modes .* t)]
        (y, y)
    end
    out = sum(path)
end

# The interval of the position is wider than x. Only the values of the cells prove it,
# through a sum, a minimum and a condition that are formed in several steps.
@kernel by_steps(x, n, k, s) = begin
    out = plate(1:length(x)) do i
        g = div(i - 1, n) + 1
        t = i - (g - 1) * n
        a = x[1 + (t - 1) + (g - 1) * n - s]
        b = x[min(i + 1, length(x), k * n)]
        0 < t && t + g > 2 && i > 1 ? a * x[i - 1] - b : a - b
    end
end
@testset "A position formed in several steps" begin
    d = (x=[1.5, -0.5, 2.0, 0.25, 3.0, -1.0], n=3, k=2, s=0)
    check(by_steps, d, (x=collect(1.0:8), n=2, k=4, s=0))
    @test_throws "index outside" emit(by_steps, (; d..., s=1))
end

@testset "Entries of a vector are not values of the steps" begin
    check(positions, (; modes=[2, 1], x=collect(1.0:4)))
    @test_throws BoundsError RK.prepare(positions; want=:out)([2, 1], collect(1.0:3))
    @test_throws "index outside" emit(positions, (; modes=[2, 1], x=collect(1.0:3)))
    # The products are 2 and 8, not 2 * 1 times 1 * 2.
    @test_throws "prod of integers that the inputs do not fix" emit(step_product, (; modes=[2, 1], x=collect(1.0:4)))
end

@kernel cell_products(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        prod(v .* a) + prod(v)
    end
end
@kernel cell_product(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        a * prod(v)
    end
end
@testset "A product per cell" begin
    y = [[0.3, -0.5], [0.2, 0.1, 0.4]]
    check(cell_products, (; y, a=1.5), (; y=[[0.3], [0.2, 0.0, 0.4], [2.0, 1.5]], a=1.5))
    # The product of an empty cell is one.
    check(cell_product, (; y, a=1.5), (; y=[[0.3], V(), [0.2, 0.1], V()], a=1.5))
end

@kernel differences(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        n = length(v)
        d = v[2:n] .- v[1:(n - 1)]
        sum(d .* d .* a)
    end
end
@kernel three(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        n = length(v)
        c = v .* a
        sum(c[3:n] .* v[2:(n - 1)] .* c[1:(n - 2)])
    end
end
@kernel each_difference(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        n = length(v)
        (v[2:n] .- v[1:(n - 1)]) .* a
    end
end
@kernel two_vectors(y::Vector{V}, z::Vector{V}, a::Float64) = begin
    out = plate(y, z) do v, u
        n = length(v)
        sum(v[2:n] .* exp.(a .* u[2:n])) + prod(u[1:(n - 1)])
    end
end
@kernel shared_vector(y::Vector{V}, s::V) = begin
    out = plate(y) do v
        n = length(v)
        sum(v .* s[1:n]) + sum(v[1:(n - 1)] .* s[2:n])
    end
end
@kernel logs(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        sum(log.(v[1:length(v)] .* a))
    end
end
@kernel stepped(y::Vector{V}, a::Float64) = begin
    out = plate(y) do v
        n = length(v)
        d = v[2:n] .- v[1:(n - 1)]
        s = plate(1:(n - 1)) do t
            d[t] * v[t] * a * t
        end
        sum(s)
    end
end
@testset "Ranges of a cell's own vector" begin
    y = [[0.3, 0.5, 0.9, 1.1], [0.2, 0.1, 0.4], [1.3, 0.7, 0.2]]
    short, same = [[0.3, 0.5], [0.2, 0.1, 0.4]], [[0.3, 0.5, 0.8], [0.2, 0.1, 0.4]]
    for k in (differences, each_difference, stepped)
        check(k, (; y, a=0.6), (; y=short, a=0.6), (; y=same, a=0.6))
    end
    check(three, (; y, a=0.6), (; y=same, a=0.6))
    check(two_vectors, (; y, z=reverse.(y), a=0.6), (; y=short, z=reverse.(short), a=0.6))
    s = [0.6, 1.2, 0.3, 0.9]
    check(shared_vector, (; y, s), (; y=short, s=s[1:3]))
    # Only a range without an entry in some cell is refused.
    check(logs, (; y, a=0.6), (; y=[[0.3], V(), [0.2, 0.1], V()], a=0.6))
    single = [[0.3], [0.2, 0.1]]
    @test_throws "a range 2:length(v) that is empty in a cell" emit(differences, (; y=single, a=0.6))
    @test_throws "a range 1:(length(v) - 1) that is empty in a cell" emit(shared_vector, (; y=single, s))
    @test_throws "a range that ends outside a vector" emit(two_vectors, (; y=short, z=reverse(short), a=0.6))
    @test_throws "a range that ends outside a vector" emit(shared_vector, (; y, s=s[1:3]))
end

@kernel until(y::Vector{V}, n::VI) = begin
    out = plate(y, n) do v, m
        sum(v[1:m])
    end
end
@kernel until_each(y::Vector{V}, n::VI) = begin
    out = plate(y, n) do v, m
        s = plate(eachindex(v)) do t
            t <= m ? log(v[t]) : 0.0
        end
        sum(s)
    end
end
@testset "A range that ends at a number of the cell" begin
    y, same = [[0.3, 0.5], [0.2, 0.1, 0.4]], [[0.3, 0.5, 0.8], [0.2, 0.1, 0.4]]
    for d in ((; y, n=[1, 2]), (; y=same, n=[2, 2]))
        @test_throws "a range whose ends are values of each cell" emit(until, d)
    end
    # The message names this form.
    check(until_each, (; y, n=[1, 2]), (; y=same, n=[2, 2]), (; y=[[0.3], V(), [0.2, 0.1]], n=[1, 0, 1]))
end

end

module FlatPPLElementwiseHelperTests
# Ordinary helpers of any number of arguments. They compare the sizes of their
# containers in a closure, then call a scalar function for every entry with a
# tag and a scope that all calls share.

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
import SpecialFunctions, LogExpFunctions, LinearAlgebra
using ReactiveKernels: @kernel, @traceable, plate
using ..FlatPPLSlopes: Slope

using ..FlatPPLValues: evaluate

const V = Vector{Float64}
const M = Matrix{Float64}
emit(k, d) = RK.flatppl_source(k, d; want=:y)
native(k, d) = RK.prepare(k; want=:y)(values(d)...)

module Scalars
grow(x, y) = exp(x) * y
affine(a, x, b) = a * x - b
log_or_zero(x) = x > 0 ? log(x) : 0.0
end
struct Scope{Owner} end
const SCALARS = Scope{Scalars}()
check_sizes(x, y) = size(x) == size(y) ||
    throw(DimensionMismatch("the sizes $(size(x)) and $(size(y)) differ"))
matching(tag, first, x) = first
matching(tag, ::Nothing, x::AbstractArray) = x
matching(::Val{name}, first::AbstractArray, x::AbstractArray) where {name} = (check_named(name, first, x); first)
check_named(name, x, y) = check_sizes(x, y)
callee(::Scope{Owner}, ::Val{name}) where {Owner,name} = getglobal(Owner, name)
result_of(scope, f, args::Tuple, y) = y
function scalar_call(tag::Val, scope, args::Vararg{Any,N}) where {N}
    f = callee(scope, tag)
    result_of(scope, f, args, f(args...))
end
function elementwise(tag::Val, scope, args::Vararg{Any,N}) where {N}
    Base.afoldl((first, x) -> matching(tag, first, x), nothing, args...)
    scalar_call.(Ref(tag), Ref(scope), args...)
end
gather_exp(x, idx) = elementwise(Val(:exp), Scope{Base}(), x[idx])
grow(x, y) = elementwise(Val(:grow), SCALARS, x, y)
affine(a, x, b) = elementwise(Val(:affine), SCALARS, a, x, b)
gather_affine(a, x, b, i, j) = affine(a, x[i], b[j])

# The value, and the slope along every entry of a real input, are those of the
# Julia helper itself.
along(x, entry) = Slope.(x, LinearIndices(x) .== entry)
along(x::Float64, entry) = Slope(x, 1.0)
pack(x) = x isa Vector{<:Vector} ? RK.flatppl_segments(x) : x
function check(k, f, d)
    src, julia = emit(k, d), f(values(d)...)
    @test src.dims == size(julia)
    @test evaluate(src, map(pack, d)) ≈ native(k, d) ≈ julia
    for (name, x) in pairs(d), entry in eachindex(x)
        eltype(x) === Float64 || continue
        moved = merge(d, NamedTuple{(name,)}((along(x, entry),)))
        ours, expected = evaluate(src, map(pack, moved)), f(values(moved)...)
        @test getfield.(ours, :value) ≈ getfield.(expected, :value)
        @test getfield.(ours, :slope) ≈ getfield.(expected, :slope)
    end
    src
end

@kernel gathered(x::V, idx::Vector{Int}) = y = gather_exp(x, idx)
@kernel grown(x, z) = y = grow(x, z)
@kernel combined(a, x, b) = y = affine(a, x, b)
@kernel gathered_affine(a::Float64, x::V, b::V, i::Vector{Int}, j::Vector{Int}) = y = gather_affine(a, x, b, i, j)

@testset "A helper compares sizes in a closure and shares a tag" begin
    small = (x=[0.1, -0.5], idx=[2, 1, 2])
    src = check(gathered, gather_exp, small)
    # The check has no text of its own.
    @test src.text == "kernel_helper1(arg1) = exp(arg1)\nkernel(port1, port2) = kernel_helper1.(port1[port2])"
    @test src.inputs == [:x, :idx]
    for d in ((x=small.x, idx=[1, 1, 1]), (x=[0.3], idx=[1]), (x=[-0.8, 0.4, 0.5, 0.7], idx=[3, 1, 2, 4, 1]),
              (x=sin.(1.0:40), idx=mod1.(7 .* (1:90), 40)))
        @test check(gathered, gather_exp, d).text == src.text
    end
    x, z, m = [0.2, -0.3, 0.9], [0.7, 0.4, -1.1], [0.1 0.2 0.3; 0.4 -0.5 0.6]
    pairs_text = check(grown, grow, (; x, z)).text
    @test check(grown, grow, (; x=sin.(1.0:50), z=cos.(1.0:50))).text == pairs_text
    for d in ((; x, z=0.7), (; x=0.2, z), (; x=0.2, z=0.7), (; x=[0.2], z=[0.7]), (; x=m, z=0.7), (; x=0.2, z=m),
              (; x=m, z=2.0 .* m))
        check(grown, grow, d)
    end
    for a in (0.3, x), b in (0.5, z), c in (0.7, x .* z)
        check(combined, affine, (; a, x=b, b=c))
    end
    d = (; a=0.3, x, b=z, i=[3, 3, 1, 2], j=[1, 2, 2, 1])
    src = check(gathered_affine, gather_affine, d)
    @test check(gathered_affine, gather_affine, (; d..., i=[1, 2], j=[3, 3])).text == src.text
    @test check(gathered_affine, gather_affine, (; d..., i=repeat(d.i, 30), j=repeat(d.j, 30))).text == src.text
end

@testset "The size check of a helper is never dropped" begin
    m = ones(2, 2)
    for d in ((x=[1.0, 2.0], z=[3.0]), (x=[1.0], z=[2.0, 3.0]), (x=m, z=[1.0, 2.0]), (x=m, z=ones(2, 3)))
        @test_throws DimensionMismatch native(grown, d)
        @test_throws "a check fails for these inputs" emit(grown, d)
    end
    @test_throws "a check fails for these inputs" emit(combined, (a=0.3, x=[1.0, 2.0], b=[1.0]))
    d = (a=0.3, x=[1.0, 2.0], b=[1.0, 2.0], i=[1, 2, 1], j=[1, 2])
    @test_throws DimensionMismatch native(gathered_affine, d)
    @test_throws "a check fails for these inputs" emit(gathered_affine, d)
end

# A check that a closure makes of the values, which FlatPPL cannot express.
function positive(args...)
    foreach_argument(x -> sum(x) > 0 || throw(DomainError(x)), args...)
    args[1]
end
foreach_argument(f, x) = f(x)
@kernel checked_values(x::V) = y = positive(x)

# Functions that capture numbers and constants, called with and without a dot.
scaled(a, x) = (v -> a * v).(x)
total(a, x) = sum(v -> exp(a * v), x)
applied(a, x) = (v -> a * sum(v))(x)
within(a, x) = (v -> (u -> a * u - v)(v)).(x)
times(::Val{K}, x) where {K} = (v -> K * v).(x)
thrice(a, x) = a .* times(Val(3), x)
shared_number(a, x) = Scalars.grow.(Ref(a), x)
all_shared(a, x) = scalar_call.(Ref(Val(:grow)), Ref(SCALARS), Ref(a), 0.5) .* x
apply_tag(::Val{f}, args...) where {f} = f(args...)
@traceable function by_function(tag, args...)
    Base.afoldl((first, x) -> matching(:tag, first, x), nothing, args...)
    apply_tag.(Ref(tag), args...)
end
matching(tag::Symbol, first::AbstractArray, x::AbstractArray) = (check_sizes(first, x); first)
exp_scaled(a, x) = a .* by_function(Val(exp), x)

@testset "A helper calls the functions that it defines" begin
    @kernel scaled_k(a::Float64, x::V) = y = scaled(a, x)
    @kernel total_k(a::Float64, x::V) = y = total(a, x)
    @kernel applied_k(a::Float64, x::V) = y = applied(a, x)
    @kernel within_k(a::Float64, x::V) = y = within(a, x)
    @kernel thrice_k(a::Float64, x::V) = y = thrice(a, x)
    @kernel number_k(a::Float64, x::V) = y = shared_number(a, x)
    @kernel shared_k(a::Float64, x::V) = y = all_shared(a, x)
    @kernel function_k(a::Float64, x::V) = y = exp_scaled(a, x)
    for (k, f) in ((scaled_k, scaled), (total_k, total), (applied_k, applied), (within_k, within),
                   (thrice_k, thrice), (number_k, shared_number), (shared_k, all_shared), (function_k, exp_scaled))
        text = check(k, f, (; a=0.3, x=[0.2, -0.7])).text
        @test check(k, f, (; a=-1.2, x=sin.(1.0:30))).text == text
    end
end

@kernel by_row(m::M, idx::Vector{Int}, s::V) = begin
    y = plate(eachrow(m), s) do r, c
        sum(grow(r[idx], c)) + sum(gather_exp(r, idx))
    end
end
@kernel in_arm(x::V, z::V, flag::Bool) = y = flag ? sum(grow(x, z)) : z[1]
@kernel guarded(x::V, flag::Bool) = y = flag ? sum(elementwise(Val(:log_or_zero), SCALARS, x)) : 0.0

halves(a, x) = a > 0 ? sum(v -> log(a) * v, x) + sum((v -> v / a).(x)) : a
@kernel closure_in_arm(a::Float64, x::V) = y = halves(a, x)

@testset "Such a helper in a plate and in an arm" begin
    d = (; m=[0.1 0.2 0.3; 0.4 -0.5 0.6], idx=[2, 3, 2, 1], s=[0.7, -0.2])
    src = emit(by_row, d)
    @test evaluate(src, d) ≈ native(by_row, d)
    d = (; m=sin.(reshape(1.0:20, 5, 4)), idx=[4, 1], s=[0.7, -0.2, 0.1, 0.4, 0.5])
    @test emit(by_row, d).text == src.text
    @test evaluate(src, d) ≈ native(by_row, d)
    for flag in (true, false)
        d = (; x=[0.2, 0.3], z=[0.7, -0.4], flag)
        @test evaluate(emit(in_arm, d), d) ≈ native(in_arm, d)
        d = (; x=[2.0, -1.0, 0.0], flag)
        src = emit(guarded, d)
        @test evaluate(src, d) ≈ native(guarded, d)
    end
    @test_throws "a check fails for these inputs" emit(in_arm, (; x=[0.2, 0.3], z=[0.7], flag=true))
    for a in (0.7, -0.7)
        d = (; a, x=[2.0, 0.5])
        @test evaluate(emit(closure_in_arm, d), d) ≈ native(closure_in_arm, d)
    end
end

weighted(w, x) = (v -> sum(w) * v).(x)
shared_array(w, x) = ((q, v) -> sum(q) * v).(Ref(w), x)
over_map(w, x) = map(v -> v * w[1], x)
over_iterator(w, x) = [v * w[1] for v in x]
reassigned(w, x) = (a = w[1]; f = v -> a * v; a = 2.0; f.(x))
escaping(w, x) = maker(w[1]).(x)
maker(a) = v -> a * v
passed_ref(w, x) = sum(Ref(w)) .* x
unread(w, x) = elementwise(Val(:absent), SCALARS, x)
struct Point
    a::Float64
end
@eval built(w, x) = $(Expr(:new, Point, :(w[1]))).a .* x

@testset "What a helper cannot do with a function or a Ref" begin
    refused(k) = emit(k, (; w=[0.3, 0.4], x=[1.0, 2.0]))
    shares = "Only a number or a constant can be shared"
    @kernel weighted_k(w::V, x::V) = y = weighted(w, x)
    @kernel array_k(w::V, x::V) = y = shared_array(w, x)
    @kernel map_k(w::V, x::V) = y = over_map(w, x)
    @kernel iterator_k(w::V, x::V) = y = over_iterator(w, x)
    @kernel reassigned_k(w::V, x::V) = y = reassigned(w, x)
    @kernel escaping_k(w::V, x::V) = y = escaping(w, x)
    @kernel ref_k(w::V, x::V) = y = passed_ref(w, x)
    @kernel unread_k(w::V, x::V) = y = unread(w, x)
    @kernel built_k(w::V, x::V) = y = built(w, x)
    @kernel result_k(w::V, x::V) = y = Ref(x)
    for (k, message) in ((weighted_k, shares), (array_k, shares), (map_k, "as an argument of map"),
                         (iterator_k, "as an argument of Base.Generator"), (reassigned_k, "Core.Box"),
                         (escaping_k, "a helper that returns the closure"),
                         (ref_k, "Only a dotted call takes a Ref"), (built_k, "field by field"),
                         (unread_k, "absent"), (result_k, "expected one numeric result"))
        @test_throws message refused(k)
    end
    @test_throws "FlatPPL has no exceptions" emit(checked_values, (; x=[0.3, 0.4]))
end

@kernel vector_negative(x::V) = y = -x
half_down(x) = 0.5 .* -x
gathered_down(x, i) = -x[i]
squares_down(v) = sum(-v .* v) + sum(-v)
@kernel halved_down(x::V) = y = half_down(x)
@kernel gathered_negative(x::V, i::Vector{Int}) = y = gathered_down(x, i)
@kernel rows_down(m::M) = begin
    y = plate(eachrow(m)) do r
        squares_down(r)
    end
end
@kernel ragged_down(x::V, cells::Vector{Vector{Int}}) = begin
    y = plate(cells) do i
        v = x[i]
        sum(-v .* v) + sum(-v)
    end
end
@kernel log_down(x::V, flag::Bool) = y = flag ? sum(-log.(x)) + sum(-x) : x[1]

@testset "Unary minus negates a whole real vector" begin
    same(k, f, ds...) = @test allequal(check(k, f, d).text for d in ds)
    lengths = ((; x=[0.4, -1.3, 0.0]), (; x=[2.5]), (; x=sin.(1.0:60)))
    @test emit(vector_negative, first(lengths)).text == "kernel(port1) = (-port1)"
    same(vector_negative, -, lengths...)
    same(halved_down, half_down, lengths...)
    same(gathered_negative, gathered_down, (; x=[0.4, -1.3], i=[2, 2, 1]), (; x=sin.(1.0:9), i=mod1.(1:40, 9)))
    # Zero, infinity and NaN are the ones of Julia.
    d = (; x=[0.0, -0.0, Inf, -Inf, NaN])
    @test isequal(evaluate(emit(vector_negative, d), d), native(vector_negative, d))
    same(rows_down, m -> map(squares_down, eachrow(m)), (; m=[0.1 0.2; 0.4 -0.5]), (; m=sin.(reshape(1.0:21, 7, 3))))
    same(ragged_down, (x, cells) -> [squares_down(x[i]) for i in cells],
         (; x=[0.1, 0.2, 0.7], cells=[[1, 3], [2]]), (; x=sin.(1.0:30), cells=[collect(1:5), [2, 2], collect(3:30)]))
    for d in ((; x=[0.4, 1.3], flag=true), (; x=[-0.4, 1.3], flag=false))
        check(log_down, (x, flag) -> flag ? sum(-log.(x)) + sum(-x) : x[1], d)
    end
    @kernel negative_counts(i::Vector{Int}) = y = -i
    @kernel negative_matrix(m::M) = y = -m
    @test_throws "no recorded source for -" emit(negative_counts, (; i=[1, 2]))
    @test_throws "no recorded source for -" emit(negative_matrix, (; m=ones(2, 2)))
end

@kernel vector_times(x::V, a::Float64) = y = x * a
@kernel times_vector(x::V, a::Float64) = y = a * x
@kernel vector_over(x::V, a::Float64) = y = x / a
@kernel vector_twice(x::V) = y = 2 * x
@kernel vector_times_count(x::V, n::Int) = y = x * n
@kernel vector_over_count(x::V, n::Int) = y = x / n
@kernel scaled_twice(x::V, a::Float64) = y = 0.5 * x * a / 3
scaled_total(v, a) = sum(v * a) + sum(a * v) + sum(v / a)
standardized(v, a, b) = (v .- a) / b
@kernel standardized_vector(x::V, a::Float64, b::Float64) = y = standardized(x, a, b)
@kernel rows_scaled(m::M, a::Float64) = begin
    y = plate(eachrow(m)) do r
        scaled_total(r, a)
    end
end
@kernel cells_scaled(x::V, cells::Vector{Vector{Int}}, b::V) = begin
    y = plate(cells, b) do i, a
        v = x[i]
        sum(v * a) + sum(a * v) + sum(v / a)
    end
end
@kernel shared_scaled(x::V, b::V) = begin
    y = plate(b) do a
        sum(x .* a)
    end
end
@kernel shared_times(x::V, b::V) = begin
    y = plate(b) do a
        sum(x * a)
    end
end
@kernel integers_first(x::V, n::Int) = y = 2 * n * x
@kernel integers_first_in_arm(x::V, n::Int) = y = x[1] > 0 ? 2 * n * x : x
@kernel integers_first_scalar(x::V, n::Int) = y = x[1] > 0 ? 2 * n * x[1] : x[1]
@kernel single_first(x::V, n::Int) = y = 0.1f0 * n * x
@kernel single_first_scalar(x::V, n::Int) = y = 0.1f0 * n * x[1]
@kernel single_twice(x::V, n::Int) = y = 1f30 * 1f30 * x
struct Scaled
    w::V
    s::Float64
end
whole_times(p, y) = p.w * y
whole_dotted(p, y) = p.w .* y
whole_vector(p, y) = p.w
whole_number(p, y) = p.s
whole_sum(p, y) = sum(p.w) * y + p.s
@kernel record_times(p::Scaled, b::V) = y = whole_times.(Ref(p), b)
@kernel record_dotted(p::Scaled, b::V) = y = whole_dotted.(Ref(p), b)
@kernel record_vector(p::Scaled, b::V) = y = whole_vector.(Ref(p), b)
@kernel record_number(p::Scaled, b::V) = y = whole_number.(Ref(p), b)
@kernel record_sum(p::Scaled, b::V) = y = whole_sum.(Ref(p), b)
@kernel over_in_arm(x::V, a::Float64, flag::Bool) = y = flag ? sum(x / a) + sum(log.(x) * a) : x[1] + a
@kernel integer_beside(cells::Vector{V}, n::Int) = begin
    y = plate(cells) do v
        sum(1 .- v .* v) + sum(2 * v) + sum(v ./ n) + sum(n .- v)
    end
end
@kernel integer_each(x::V, cells::Vector{Vector{Int}}, ns::Vector{Int}) = begin
    y = plate(cells, ns) do i, n
        v = x[i]
        sum(1 .- v .* v) + sum(n .- v) + sum(v * n) + sum(v / 2)
    end
end
@kernel cells_unaligned(cells::Vector{V}, others::Vector{V}) = begin
    y = plate(cells, others) do v, w
        sum(1 .- v .* w)
    end
end

@testset "A whole real vector times or over a number" begin
    same(k, f, ds...) = @test allequal(check(k, f, d).text for d in ds)
    lengths(rest...) = map(x -> merge((; x), rest...), ([0.4, -1.3, 0.0], [2.5], sin.(1.0:60)))
    # The call is the dotted one.
    for (k, f) in ((vector_times, (x, a) -> x * a), (times_vector, (x, a) -> a * x), (vector_over, (x, a) -> x / a),
                   (scaled_twice, (x, a) -> 0.5 * x * a / 3))
        same(k, f, lengths((; a=-1.7))...)
    end
    same(vector_twice, x -> 2 * x, lengths((;))...)
    same(vector_times_count, (x, n) -> x * n, lengths((; n=3))...)
    same(vector_over_count, (x, n) -> x / n, lengths((; n=3))...)
    same(standardized_vector, standardized, lengths((; a=0.3, b=1.9))...)
    # Zero, infinity and NaN are the ones of Julia.
    for k in (vector_times, times_vector, vector_over), a in (0.0, -2.0, Inf)
        d = (; x=[0.0, -0.0, Inf, -Inf, NaN], a)
        @test isequal(evaluate(emit(k, d), d), native(k, d))
    end
    same(rows_scaled, (m, a) -> map(r -> scaled_total(r, a), eachrow(m)),
         (; m=[0.1 0.2; 0.4 -0.5], a=1.7), (; m=sin.(reshape(1.0:21, 7, 3)), a=1.7))
    same(cells_scaled, (x, cells, b) -> [scaled_total(x[i], a) for (i, a) in zip(cells, b)],
         (; x=[0.1, 0.2, 0.7], cells=[[1, 3], [2]], b=[0.4, -1.1]),
         (; x=sin.(1.0:30), cells=[collect(1:5), [2, 2], collect(3:30)], b=[0.4, -1.1, 2.0]))
    # A vector that all cells share, with as many entries as there are cells and with more.
    for d in ((; x=[0.4, -1.3], b=[0.7, 2.0]), (; x=[0.4, -1.3, 0.2], b=[0.7, 2.0]))
        dotted = try emit(shared_scaled, d) catch e; e end
        if dotted isa Exception
            @test_throws typeof(dotted) emit(shared_times, d)
        else
            check(shared_times, (x, b) -> [sum(x * a) for a in b], d)
        end
    end
    # An integer beside the vector of a cell, with cells of one length, of several and of none.
    beside(v, n) = sum(1 .- v .* v) + sum(2 * v) + sum(v ./ n) + sum(n .- v)
    each_cell(cells, n) = [beside(v, n) for v in cells]
    same(integer_beside, each_cell, (; cells=[[0.2], [0.6, 0.8]], n=3), (; cells=[[0.2, -0.1, 0.4], [0.7], sin.(1.0:9)], n=2))
    check(integer_beside, each_cell, (; cells=[[0.2, 0.3], [0.6, 0.8]], n=3))
    check(integer_beside, each_cell, (; cells=[[0.2], Float64[], [0.6, 0.8]], n=3))
    each(x, cells, ns) = [(v = x[i]; sum(1 .- v .* v) + sum(n .- v) + sum(v * n) + sum(v / 2)) for (i, n) in zip(cells, ns)]
    for cells in ([[1, 3], [2, 2]], [[1, 3], [2]], [[1, 2, 3], [2], [3]])
        check(integer_each, each, (; x=[0.1, -0.2, 0.7], cells, ns=[3, -1, 2][1:length(cells)]))
    end
    @test_throws ArgumentError emit(cells_unaligned, (; cells=[[0.2, 0.3], [0.6, 0.8]], others=[[0.2], [0.6, 0.8]]))
    # The arm that is not taken leaves no NaN in a slope.
    for d in ((; x=[0.4, 1.3], a=0.7, flag=true), (; x=[-0.4, 1.3], a=0.0, flag=false))
        check(over_in_arm, (x, a, flag) -> flag ? sum(x / a) + sum(log.(x) * a) : x[1] + a, d)
    end
    # An integer that divides has to be positive, in the dotted call too.
    @test_throws ArgumentError emit(vector_over_count, (; x=[1.0, 2.0], n=-2))
    # Julia multiplies from the left. Integers come first as integers, which do not become reals
    # where they overflow, and single precision is not translated.
    for k in (integers_first, integers_first_in_arm, integers_first_scalar), n in (3, -5, 0)
        d = (; x=[1.0, 2.0], n)
        @test evaluate(emit(k, d), d) == native(k, d)
    end
    for k in (integers_first, integers_first_in_arm, integers_first_scalar)
        @test_throws OverflowError emit(k, (; x=[1.0, 2.0], n=2^62))
    end
    for k in (single_first, single_first_scalar, single_twice)
        @test_throws "arithmetic on the Float32" emit(k, (; x=[1.0, 2.0], n=3))
    end
    # A dotted call over a record: its vector is whole in each cell, also where it has as many
    # entries as there are cells.
    for b in ([0.7, -0.2], [0.7, -0.2, 3.0]), k in (record_times, record_dotted, record_vector, record_number)
        @test_throws ArgumentError emit(k, (; p=Scaled([0.4, 1.3], 0.7), b))
    end
    let d = (; p=Scaled([0.4, 1.3], 0.7), b=[0.7, -0.2])
        @test evaluate(emit(record_sum, d), d) ≈ native(record_sum, d)
    end
    # What Julia refuses, or takes as another product, stays refused.
    @kernel vector_product(x::V, z::V) = y = x * z
    @kernel counts_times(i::Vector{Int}, a::Float64) = y = i * a
    @kernel matrix_times(m::M, a::Float64) = y = m * a
    @test_throws ArgumentError emit(vector_product, (; x=[1.0, 2.0], z=[1.0, 2.0]))
    @test_throws ArgumentError emit(counts_times, (; i=[1, 2], a=2.0))
    @test_throws ArgumentError emit(matrix_times, (; m=ones(2, 2), a=2.0))
end

# Private buffers. The plain functions exercise the lowered Julia reader,
# and the recorded one keeps the same control flow as a source provider.
function proportions(a, n)
    v = Vector{Float64}(undef, n)
    for i in 1:n
        if i <= a
            v[i] = exp(a - i)
        else
            v[i] = log(i - a)
        end
    end
    v / sum(v)
end
@kernel normalized(a::Float64, n::Int) = y = proportions(a, n)

function weighted_sum_at_each_index(x, w)
    v = Array{Float64}(undef, length(x))
    for i in eachindex(x)
        s = 0.0
        for j in 1:length(w)
            k = i - j + 1
            s = s + (k >= 1 ? w[j] * x[k] : 0.0)
        end
        v[i] = s
    end
    v
end
@kernel filtered(x::V, w::V) = y = weighted_sum_at_each_index(x, w)

private_storage(dims) = Array{Float64}(undef, dims)
function storage_source(f, types)
    f === private_storage && types === Tuple{Tuple{Int}} || return nothing
    RK.TraceableSource((:dims,), :(Array{Float64}(undef, dims)), @__MODULE__)
end
RK.register_source_provider!(storage_source)

@traceable function previous_values(x, w, a, n)
    m = size(x, 1)
    r = length(w)
    v = private_storage((m,))
    for i in 1:m
        if i <= n
            v[i] = a * i
        else
            s = 0.0
            for j in 1:r
                previous = i - j >= 1 ? v[i - j] : 0.0
                s = s + w[j] * previous
            end
            v[i] = exp(x[i] - s) * s
        end
    end
    v
end
@kernel previous(x::V, w::V, a::Float64, n::Int) = y = previous_values(x, w, a, n)

function successive(x, a)
    v = Vector{Float64}(undef, length(x))
    v[1] = a * x[1]
    for i in 2:length(x)
        v[i] = v[i-1] * a + x[i]
    end
    v
end
@kernel successive_values(x::V, a::Float64) = y = successive(x, a)

@traceable function stationary(x, a, scale)
    v = Vector{Float64}(undef, length(x))
    v[1] = scale * x[1] / sqrt(1.0 - a * a)
    for i in 2:length(x)
        v[i] = a * v[i-1] + scale * x[i]
    end
    v
end
@kernel trajectories(cells::Vector{V}, a::Float64, scale::Float64) = begin
    y = plate(cells) do v
        stationary(v, a, scale)
    end
end
@kernel totals(x::V, groups::Vector{Vector{Int}}, a::Float64, scales::V) = begin
    y = plate(groups, scales) do g, scale
        sum(stationary(x[g], a, scale))
    end
end

@testset "A recorded helper scans each cell's vector" begin
    function separate(x, groups, a, scales)
        map(groups, scales) do g, scale
            start = scale * x[first(g)] / sqrt(1 - a * a)
            path = [start]
            for j in g[2:end]
                push!(path, a * last(path) + scale * x[j])
            end
            sum(path)
        end
    end
    texts = map(((1, 1), (3, 3), (2, 8), (6, 2))) do (m, n)
        x = sin.(1.0:m*n)
        groups = [collect(j:m:m*n) for j in m:-1:1]
        a = -0.4
        d = (; cells=[x[g] for g in groups], a, scale=0.3)
        src = emit(trajectories, d)
        @test src.dims == (m*n,)
        expected = reduce(vcat, [stationary(v, a, d.scale) for v in d.cells])
        @test evaluate(src, map(pack, d)) ≈ reduce(vcat, native(trajectories, d)) ≈ expected
        # Move every innovation, the shared coefficient and each cell's scale.
        sums = check(totals, separate, (; x, groups, a, scales=cos.(1.0:m)))
        (src.text, sums.text)
    end
    @test allequal(texts)
    @test all(t -> count("scan(", t) == 1, first(texts))
    # A single split width cannot represent unequal lengths. An empty cell
    # has no first entry, even though its packed representation has padding.
    for cells in ([[0.2], [0.3, 0.4]], [V(), [0.3]], [V()])
        @test_throws "equal nonempty cell lengths" emit(trajectories, (; cells, a=0.1, scale=0.7))
    end
end

tick(x) = 2
@traceable function initialized(x)
    v = Vector{Float64}(undef, length(x))
    v[1] = tick(x)
    for tick in 2:length(x)
        v[tick] = v[tick-1] + x[tick]
    end
    v
end
@kernel seeded(x::V) = y = initialized(x)

# Generated helpers can check a shared dimension and pass names and
# extents along for the error message. The check precedes the first read.
function check_axis(x, axis, n, names)
    size(x, axis) == n || throw(DimensionMismatch(string(names)))
    nothing
end
@traceable function paired(x, w)
    n = size(x, 1)
    check_axis(w, 1, n, ((:x, 1, size(x, 1)), (:w, 1, size(w, 1))))
    v = private_storage((n,))
    v[1] = x[1] + w[1]
    for i in 2:n
        v[i] = v[i-1] * w[i] + x[i]
    end
    v
end
@kernel paired_values(x::V, w::V) = y = paired(x, w)

function positive(a)
    a > 0.0 || throw(DomainError(a))
    nothing
end
@traceable function checked_copy(f, x)
    f(x[1])
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = x[i]
    end
    v
end
@kernel copy_values(f, x::V) = y = checked_copy(f, x)

@testset "A helper checks a shared dimension before filling a vector" begin
    function reference(x, w)
        v = [x[1] + w[1]]
        for i in 2:length(x)
            push!(v, last(v) * w[i] + x[i])
        end
        v
    end
    texts = map((1, 2, 9)) do n
        check(paired_values, reference, (; x=sin.(1.0:n), w=cos.(1.0:n))).text
    end
    @test allequal(texts)
    @test count("scan(", first(texts)) == 1
    # Even a longer w would make every read valid, but Julia still throws.
    for m in (1, 3)
        d = (; x=[0.1, 0.3], w=ones(m))
        @test_throws DimensionMismatch paired(d.x, d.w)
        @test_throws "a check fails for these inputs" emit(paired_values, d)
    end
    x = [0.2, 0.4]
    @test_throws "a check that throws reads a value" emit(copy_values, (; f=positive, x))
    @test_throws "unexpected statement" emit(copy_values, (; f=log, x))
end

@testset "A helper fills a private vector" begin
    function ratio(a, n)
        parts = [i <= a ? exp(a - i) : log(i - a) for i in 1:n]
        parts / sum(parts)
    end
    convolution(x, w) = [sum(w[j] * x[i-j+1] for j in 1:min(i,length(w))) for i in eachindex(x)]
    function feedback(x, w, a, n)
        v = Vector{promote_type(eltype(x), eltype(w), typeof(a))}()
        for i in eachindex(x)
            s = sum((w[j] * v[i-j] for j in 1:min(i-1,length(w))); init=0.0)
            push!(v, i <= n ? a * i : exp(x[i] - s) * s)
        end
        v
    end
    function lag_one(x, a)
        y = [a * x[1]]
        for i in 2:length(x)
            push!(y, last(y) * a + x[i])
        end
        y
    end
    # Inactive log arguments can be negative, and the lag window can be
    # longer than the whole series. Neither may affect values or slopes.
    texts = map(((1, 1, 1), (2, 4, 1), (5, 2, 0), (7, 3, 2))) do (m, r, n)
        x, w = sin.(1.0:m), cos.(1.0:r) .* 0.2
        a = 0.7
        map(s -> s.text, (
            check(normalized, ratio, (; a=1.5, n=m)),
            check(filtered, convolution, (; x, w)),
            check(previous, feedback, (; x, w, a, n)),
            check(successive_values, lag_one, (; x, a))))
    end
    @test allequal(texts)
    @test count.("scan(", first(texts)) == (0, 1, 2, 1)
    x = [0.2, 0.4]
    @test evaluate(emit(seeded, (; x)), (; x)) ≈ initialized(x)
end

# CONTRIBUTING.md, Pure kernels and generated writes, Lazy branches.
# A shape coincidence or a path not taken at this binding proves neither
# full initialization nor absence of a second write.
function missing_entry(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        if x[i] > 0.0
            v[i] = x[i]
        end
    end
    v
end
function twice_written(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = x[i]
        v[i] = 0.0
    end
    v
end
function shifted(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i + 1] = x[i]
    end
    v
end
function self_read(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = x[i] + v[i]
    end
    v
end
function unguarded(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = v[i-1] + x[i]
    end
    v
end
function unfinished(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = x[i] / length(v)
    end
    v
end
const gain = 8.0
@traceable function early_read(x)
    a = gain
    gain = 2.0
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = a * x[i]
    end
    v
end
@traceable function early_check(x)
    check_axis(x, 1, n, :x)
    n = length(x)
    v = Vector{Float64}(undef, n)
    for i in 1:n
        v[i] = x[i]
    end
    v
end
@traceable function uninitialized_arm(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(v)
        if i > 1
            gain = 2.0
            v[i] = gain
        else
            v[i] = gain
        end
    end
    v
end
const buf = 1.0
@traceable function shadowed_range(x)
    buf = Vector{Float64}(undef, length(x))
    for i in 1:(ndims(buf) == 0 ? length(x) : 1)
        buf[i] = x[i]
    end
    buf
end
function unequal(x, n)
    v = Vector{Float64}(undef, n)
    for i in 1:length(x)
        v[i] = x[i]
    end
    v
end
whole_result(i) = fill(9.0, 2)
function array_in_entry(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        v[i] = ndims(whole_result(i)) * x[i]
    end
    v
end
full_count(x) = length(x)
first_only(x) = 1
@traceable function local_range(x)
    v = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        full_count = first_only
        s = 0.0
        for j in 1:full_count(x)
            s = s + x[j]
        end
        v[i] = s
    end
    v
end
@kernel filling(f, x::V) = y = f(x)
@kernel different_length(x::V, n::Int) = y = unequal(x, n)
@testset "A refused fill identifies the function and statement" begin
    x = [0.2, 0.4]
    @test_throws "early read" emit(filling, (; f=early_check, x))
    for f in (missing_entry, twice_written, shifted, self_read, unguarded, unfinished,
              early_read, uninitialized_arm, shadowed_range, array_in_entry, local_range)
        @test_throws Regex("$f.*for i") emit(filling, (; f, x))
    end
    @test_throws r"unequal.*for i" emit(different_length, (; x, n=length(x)))
end

end

module FlatPPLRowCopyTests
using Test
using ..FlatPPLValues: evaluate
using ..FlatPPLSlopes: Slope
using ReactiveKernels: @kernel, @traceable, plate, prepare, flatppl_source
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL

function copy_rows(x, rows)
    dest = Matrix{Float64}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            dest[i, j] = x[rows[i], j]
        end
    end
    dest
end
@kernel selected(x, rows) = out = copy_rows(x, rows)

# A source provider can supply the allocation, with sizes as a tuple.
storage(dims) = Array{Float64}(undef, dims)
function storage_source(f, types)
    f === storage && types === Tuple{Tuple{Int,Int}} || return nothing
    RK.TraceableSource((:dims,), :(Array{Float64}(undef, dims)), @__MODULE__)
end
RK.register_source_provider!(storage_source)
@traceable function reorder(a::Matrix, order)
    m = size(order, 1)
    n = size(a, 2)
    b = storage((m, n))
    for t in 1:m
        for k in 1:n
            b[t, k] = a[order[t], k]
        end
    end
    b
end
@traceable reorder(columns::AbstractVector, order) = reorder(reduce(hcat, columns), order)
@kernel assembled(x, rows) = begin
    columns = plate(axes(x, 2)) do j
        x[:, j]
    end
    out = reorder(columns, rows)
end

emit(k, d) = flatppl_source(k, d; want=:out)
@testset "Nested loops copy complete rows into a fresh matrix" begin
    for k in (selected, assembled)
        texts = String[]
        for (m, n, rows) in ((3, 2, [3, 1, 3, 2]), (3, 1, [2]), (1, 4, [1, 1]),
                             (1, 1, [1]), (3, 9, [2, 1]), (7, 2, repeat([7, 1, 3], 8)))
            x = Float64[10i+j for i in 1:m, j in 1:n]
            d = (; x, rows)
            expected = x[rows, :]
            @test copy_rows(x, rows) == expected
            @test prepare(k; want=:out)(x, rows) == expected
            src = emit(k, d)
            push!(texts, src.text)
            @test src.dims == size(expected)
            @test evaluate(src, d) == expected
            @test evaluate(src, (; x, rows=reverse(rows))) == reverse(expected; dims=1)
        end
        @test allequal(texts)

        # Every occurrence of a row contributes to the derivative of a
        # weighted sum. The middle row is never selected.
        x = [1.0 2.0; 3.0 4.0; 5.0 6.0]
        rows = [3, 1, 3]
        weights = [2.0 3.0; 5.0 7.0; 11.0 13.0]
        src = emit(k, (; x, rows))
        gradient = map(CartesianIndices(x)) do ij
            dx = zeros(size(x))
            dx[ij] = 1.0
            y = evaluate(src, (; x=Slope.(x, dx), rows))
            sum(weights .* getfield.(y, :slope))
        end
        @test gradient == [5.0 7.0; 0.0 0.0; 13.0 16.0]
        for invalid in ([0], [-1, 2], [1, 4])
            @test_throws BoundsError copy_rows(x, invalid)
            @test_throws "row index outside" emit(k, (; x, rows=invalid))
        end
        @test_throws "empty input" emit(k, (; x, rows=Int[]))
        @test_throws "empty input" emit(k, (; x=zeros(3, 0), rows))
    end
end

@traceable function partial(x, rows, n)
    y = Matrix{Float64}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        for j in 1:n
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function other_width(x, rows, n)
    y = Matrix{Float64}(undef, length(rows), n)
    for i in 1:length(rows)
        for j in 1:n
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function other_height(x, rows, n)
    y = Matrix{Float64}(undef, n, size(x, 2))
    for i in 1:n
        for j in 1:size(x, 2)
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function extra_read(x, rows, n)
    y = Matrix{Float64}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        x[0, i]
        for j in 1:size(x, 2)
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function alias(x, rows, n)
    y = x
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function escaped(x, rows, n)
    y = Matrix{Float64}(undef, length(rows), size(x, 2))
    z = y
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            y[i, j] = z[rows[i], j]
        end
    end
    y
end
@traceable function narrower(x, rows, n)
    y = Matrix{Float32}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            y[i, j] = x[rows[i], j]
        end
    end
    y
end
@traceable function transposed_write(x, rows, n)
    y = Matrix{Float64}(undef, length(rows), size(x, 2))
    for i in 1:length(rows)
        for j in 1:size(x, 2)
            y[j, i] = x[rows[i], j]
        end
    end
    y
end
@kernel attempt(f, x, rows, n) = out = f(x, rows, n)
@testset "A square example cannot prove full coverage or ownership" begin
    x = [1.0 2.0; 3.0 4.0]
    rows = [2, 1]
    for n in (1, 2, 3)
        @test_throws "cover the allocation" emit(attempt, (; f=partial, x, rows, n))
        @test_throws "matrix dimensions" emit(attempt, (; f=other_width, x, rows, n))
        @test_throws "matrix dimensions" emit(attempt, (; f=other_height, x, rows, n))
    end
    @test_throws BoundsError other_width(x, rows, 3)
    @test_throws BoundsError other_height(x, rows, 3)
    @test_throws BoundsError extra_read(x, rows, 2)
    for f in (alias, escaped, narrower, transposed_write, extra_read)
        @test_throws Regex("$f.*for i") emit(attempt, (; f, x, rows, n=2))
    end
    @test x == [1.0 2.0; 3.0 4.0]
end
end

module FlatPPLIntervalLoopTests
using Test
using ..FlatPPLValues: evaluate
using ..FlatPPLSlopes: Slope
using ReactiveKernels: @kernel, flatppl_source

# Each entry adds up a range of its own.
function interval_sums(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.0
        for t in first[i]:last[i]
            s = s + x[t]
        end
        y[i] = s
    end
    y
end
@kernel sums(x, first, last) = y = interval_sums(x, first, last)

# A weighted history inside each step of the range. The guard keeps the
# innermost sum from reading before the first row.
function delayed_means(A, W, D, R, first, last, group, day, effect, scale)
    lags, parts = size(D, 1), size(A, 2)
    out = Vector{Float64}(undef, length(first))
    for r in 1:length(first)
        g = group[r]
        total = 0.0
        for t in first[r]:last[r]
            delayed = 0.0
            for lag in 1:lags
                u = t - lag + 1
                if u >= 1
                    weighted = 0.0
                    for k in 1:parts
                        weighted = weighted + A[u, k] * W[k, g]
                    end
                    delayed = delayed + D[lag, g] * exp(R[u, g]) * weighted
                end
            end
            total = total + scale[g] * effect[day[t]] * delayed
        end
        out[r] = total + 1e-8
    end
    out
end
@kernel means(A, W, D, R, first, last, group, day, effect, scale) =
    y = delayed_means(A, W, D, R, first, last, group, day, effect, scale)
mean_data(first, last, group; steps=6, lags=3, parts=2) =
    (; A=[1.0 + sin(i + 2j) for i in 1:steps, j in 1:parts], W=[0.3k + 0.1g for k in 1:parts, g in 1:2],
       D=[1 / (l + g) for l in 1:lags, g in 1:2], R=[cos(i - j) / 3 for i in 1:steps, j in 1:2],
       first, last, group, day=[mod1(i, 3) for i in 1:steps], effect=[0.8, 1.0, 1.3], scale=[2.0, 5.0])

# The initial value differs between the entries, and an `if` without an else
# keeps the sum. The range has a literal start.
function seeded_tails(x, base, last)
    y = Vector{Float64}(undef, length(last))
    for i in 1:length(last)
        s = base[i]
        for t in 2:last[i]
            if x[t] > 0.0
                s += x[t] * x[t-1]
            end
        end
        y[i] = s / 3.0
    end
    y
end
@kernel tails(x, base, last) = y = seeded_tails(x, base, last)

function products(x, w)
    y = Vector{Float64}(undef, size(x, 1))
    for i in 1:size(x, 1)
        s = 0.0
        for j in 1:size(x, 2)
            p = 1.0
            for k in 1:length(w)
                p = p * (w[k] + x[i, j])
            end
            s = s + p * x[i, j]
        end
        y[i] = s
    end
    y
end
@kernel nested(x, w) = y = products(x, w)

emit(k, d) = flatppl_source(k, d; want=:y)
# Compare the values exactly, and each derivative with a central difference.
function agrees(k, f, d)
    src = emit(k, d)
    @test evaluate(src, d) == f(values(d)...)
    for (name, x) in pairs(d)
        x isa Array{Float64} || continue
        with(v) = merge(d, NamedTuple{(name,)}((v,)))
        for i in eachindex(x)
            dx = zero(x)
            dx[i] = 1.0
            slopes = [y isa Slope ? y.slope : 0.0 for y in evaluate(src, with(Slope.(x, dx)))]
            h = 1e-6
            @test slopes ≈ (f(values(with(x + h * dx))...) - f(values(with(x - h * dx))...)) / 2h atol=1e-7 rtol=1e-6
        end
    end
    src.text
end

@testset "Each entry of a filled vector sums over its own range" begin
    x = [0.3, -0.7, 1.1, 0.4, -0.2]
    # Changed, repeated, overlapping, single and empty ranges.
    texts = [agrees(sums, interval_sums, (; x, first, last)) for (first, last) in (
        ([2, 4, 3], [4, 4, 5]), ([2, 2, 2], [4, 4, 4]), ([1, 2, 1], [3, 5, 5]), ([5, 1, 3], [5, 1, 3]), ([2], [4]),
        ([3, 1, 2, 6], [2, 0, 5, 5]), ([2, 4], [1, 3]), (repeat([1, 3], 30), repeat([5, 2], 30)))]
    @test allequal(texts)

    texts = [agrees(means, delayed_means, d) for d in (
        mean_data([1, 3, 3, 2], [2, 5, 4, 1], [1, 2, 1, 2]), mean_data([6, 1], [6, 1], [1, 2]),
        mean_data([2, 4], [1, 3], [1, 2]), mean_data([1], [4], [2]; steps=4, lags=7, parts=1),
        mean_data([1, 8, 3, 1], [7, 9, 2, 9], [1, 2, 2, 1]; steps=9, lags=1, parts=5))]
    @test allequal(texts)

    # A first position after the end is an empty range in Julia, as far as it goes.
    texts = [agrees(tails, seeded_tails, (; x, base, last)) for (base, last) in (
        ([1.0, 2.0, -1.0, 0.5], [5, 0, 1, -3]), ([3.0, 4.0], [1, 0]), ([0.5], [2]))]
    @test allequal(texts)
    texts = [agrees(nested, products, (; x, w)) for (x, w) in (
        ([0.3 0.1 0.2; 1.0 -0.4 0.6], [0.5, 1.5]), (fill(0.3, 1, 1), [0.5]))]
    @test allequal(texts)
end

@testset "A range's reads are checked for the steps that Julia runs" begin
    x = [0.3, -0.7, 1.1, 0.4, -0.2]
    for (first, last) in (([2, 4], [3, 6]), ([0, 4], [3, 5]))
        @test_throws BoundsError interval_sums(x, first, last)
        @test_throws "not proven inside" emit(sums, (; x, first, last))
    end
    d = mean_data([1, 2], [2, 3], [1, 2])
    # No step reads the later days, so their values do not matter.
    @test evaluate(emit(means, merge(d, (; day=[1, 2, 3, 9, 0, 9]))), d) == delayed_means(values(d)...)
    for bad in ((; day=[1, 2, 4, 1, 1, 1]), (; group=[1, 3]))
        @test_throws BoundsError delayed_means(values(merge(d, bad))...)
        @test_throws "not proven inside" emit(means, merge(d, bad))
    end
end

# The range may start at a number that the source gives, or both ends may be
# shared numbers that the caller binds.
function from_zero(x, last)
    y = Vector{Float64}(undef, length(last))
    for i in 1:length(last)
        s = 0.5
        for t in 0:last[i]
            if t >= 1
                s = s + x[t]
            end
        end
        y[i] = s
    end
    y
end
function from_below(x, last)
    y = Vector{Float64}(undef, length(last))
    for i in 1:length(last)
        s = 0.5
        for t in -2:last[i]
            if t >= 1
                s = s + x[t]
            end
        end
        y[i] = s
    end
    y
end
function shared_start(x, first, last)
    y = Vector{Float64}(undef, length(last))
    for i in 1:length(last)
        s = 0.5
        for t in first:last[i]
            if t >= 1
                s = s + x[t]
            end
        end
        y[i] = s
    end
    y
end
function shared_end(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.5
        for t in first[i]:last
            if t >= 1
                s = s + x[t]
            end
        end
        y[i] = s
    end
    y
end
@kernel zero_start(x, last) = y = from_zero(x, last)
@kernel negative_start(x, last) = y = from_below(x, last)
@kernel one_start(x, first, last) = y = shared_start(x, first, last)
@kernel one_end(x, first, last) = y = shared_end(x, first, last)

# FlatPPL adds up the ends. An empty range stops right before its start,
# unless the source starts it at a positive number.
@testset "Literal and shared ends of a range" begin
    x = [0.3, -0.7, 1.1, 0.4, -0.2]
    for (k, f, empty) in ((zero_start, from_zero, -1), (negative_start, from_below, -3))
        texts = [agrees(k, f, (; x, last)) for last in ([3, empty], [5, 1, 0], [empty])]
        @test allequal(texts)
        @test f(x, [3, empty - 1]) == f(x, [3, empty])
        @test_throws "stops before $empty" emit(k, (; x, last=[3, empty - 1]))
    end
    # The caller's number stays data, in either position.
    texts = [agrees(one_start, shared_start, (; x, first, last)) for (first, last) in (
        (2, [4, 5, 1]), (3, [4, 5, 2]), (1, [1]), (0, [3, -1]), (-1, [3, -2]))]
    @test allequal(texts)
    texts = [agrees(one_end, shared_end, (; x, first, last)) for (first, last) in (
        ([1, 3, 2], 3), ([1, 6, 2], 5), ([0], 0), ([-1, 1], 2))]
    @test allequal(texts)
    @test_throws "3:1 stops before 2" emit(one_start, (; x, first=3, last=[4, 1]))
    @test_throws "4:2 stops before 3" emit(one_end, (; x, first=[1, 4], last=2))
end

@eval function from_lowest(x, last)
    y = Vector{Float64}(undef, length(last))
    for i in 1:length(last)
        s = 0.5
        for t in $(typemin(Int)):last[i]
            s = s + x[i]
        end
        y[i] = s
    end
    y
end
@kernel lowest_start(x, last) = y = from_lowest(x, last)
function positions(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.5
        for t in first[i]:last[i]
            s = s + (t > 0 ? 2.0 : 3.0) * x[i]
        end
        y[i] = s
    end
    y
end
@kernel signs(x, first, last) = y = positions(x, first, last)
# One step at either end of Int. No number next to it may wrap around.
@testset "A range at the ends of Int" begin
    d = (; x=[1.5], last=[typemin(Int)])
    @test evaluate(emit(lowest_start, d), d) == from_lowest(values(d)...) == [2.0]
    for last in ([-1], [typemax(Int)], [typemin(Int), typemin(Int)])
        @test_throws OverflowError emit(lowest_start, (; x=ones(length(last)), last))
    end
    for (first, last) in (([typemax(Int)], [typemax(Int)]), ([typemin(Int)], [typemin(Int)]),
                          ([typemax(Int) - 1], [typemax(Int)]))
        d = (; x=[1.5], first, last)
        @test evaluate(emit(signs, d), d) == positions(values(d)...)
    end
end

function repeated(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.0
        for t in first[i]:last[i]
            s = s + x[i]
        end
        y[i] = s
    end
    y
end
@kernel repeats(x, first, last) = y = repeated(x, first, last)
# No binding below may be run, or translated one step at a time.
@testset "The number of steps is checked before anything is that long" begin
    x = [0.5, 1.5]
    text = emit(repeats, (; x, first=[1, 2], last=[2, 2])).text
    wide = (; x, first=[1, 1], last=[2^40, 2^40])
    @test emit(repeats, wide).text == text
    @test (@allocated emit(repeats, wide)) < 2^26
    # Each range fits an Int here, but not all of them together, their ends
    # added up, or the steps with one initial value per entry.
    for (first, last) in (([-2^62, -2^62], [-1, -1]), ([typemin(Int), 1], [5, 1]),
                          (fill(typemax(Int) - 1, 2), fill(typemax(Int) - 1, 2)), ([2, 1], [typemax(Int), 1]))
        @test_throws OverflowError emit(repeats, (; x, first, last))
    end
    @test_throws OverflowError emit(tails, (; x, base=x, last=[2^62, 2^62]))
    # A read of the whole range needs only its ends. A guard needs each step.
    @test_throws "RK checks single steps only up to" emit(one_start, (; x, first=0, last=[2^40]))
end

function in_an_arm(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        if i > 1
            s = 0.0
            for t in first[i]:last[i]
                s = s + x[t]
            end
            y[i] = s
        else
            y[i] = 0.0
        end
    end
    y
end
function in_a_loop(x, first, last)
    y = Vector{Float64}(undef, length(x))
    for i in 1:length(x)
        s = 0.0
        for j in 1:length(first)
            p = x[i]
            for t in first[j]:last[j]
                p = p * x[t]
            end
            s = s + p
        end
        y[i] = s
    end
    y
end
function beside_history(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 1.0
        for t in first[i]:last[i]
            s = s + (i > 1 ? y[i-1] : 0.0) * x[t]
        end
        y[i] = s
    end
    y
end
function computed_end(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.0
        for t in first[i]:first[i]+1
            s = s + x[t]
        end
        y[i] = s
    end
    y
end
function two_locals(x, first, last)
    y = Vector{Float64}(undef, length(first))
    for i in 1:length(first)
        s = 0.0
        q = 1.0
        for t in first[i]:last[i]
            q = q * 0.5
            s = s + q * x[t]
        end
        y[i] = s
    end
    y
end
@kernel attempt(f, x, first, last) = y = f(x, first, last)
# FlatPPL takes the length of a scan from a sum of an integer input. These
# ranges have no such length, or the loop carries more than its sum.
@testset "A range without a size in FlatPPL is refused" begin
    x = [0.3, -0.7, 1.1, 0.4]
    first, last = [2, 1], [3, 2]
    for (f, message) in ((in_an_arm, "conditional arm"), (in_a_loop, "enclosing inner loop"),
                         (beside_history, "read of an earlier entry"), (computed_end, "range end"),
                         (two_locals, "expected an update of q"))
        @test all(isfinite, f(x, first, last))
        @test_throws message emit(attempt, (; f, x, first, last))
    end
    # Julia takes no step from 4 to 1. The sums of the ends would count -2.
    @test interval_sums(x, [4, 1], [1, 3])[1] == 0.0
    @test_throws "4:1 stops before 3" emit(sums, (; x, first=[4, 1], last=[1, 3]))
    @test_throws "one entry per output" emit(sums, (; x, first, last=[3, 2, 4]))
end
end

module FlatPPLColumnTests
using Test
using ..FlatPPLValues: evaluate
using ..FlatPPLSlopes: Slope
using ReactiveKernels: @kernel, @traceable, plate, prepare, flatppl_source, flatppl_segments
import ReactiveKernelsFlatPPL

emit(k, inputs) = flatppl_source(k, inputs; want=:out)
native(k, inputs) = prepare(k; want=:out)(values(inputs)...)

# The first call sees all the columns. The next call sees a matrix even
# when the plate has only one cell.
@traceable apply_columns(columns::AbstractVector{<:AbstractVector{<:Real}}, w) =
    apply_columns(reduce(hcat, columns), w)
apply_columns(a::Matrix, w) = a * w
@kernel weighted(z, w) = begin
    columns = plate(axes(z, 2)) do j
        x = z[:, j]
        ifelse.(x .> 0.0, x .* x, -x)
    end
    out = apply_columns(columns, w)
end

choose(columns::Vector{<:SubArray}) = reduce(hcat, columns)
choose(columns::Vector{Vector{Float64}}) = -1.0 .* reduce(hcat, columns)
@kernel views(z) = begin
    columns = plate(axes(z, 2)) do j
        view(z, :, j)
    end
    out = choose(columns)
end
@kernel copies(z) = begin
    columns = plate(axes(z, 2)) do j
        z[:, j]
    end
    out = choose(columns)
end
@traceable as_matrix(columns::AbstractVector{<:AbstractVector}) = reduce(hcat, columns)
@kernel rows(z) = begin
    columns = plate(axes(z, 1)) do j
        z[j, :]
    end
    out = as_matrix(columns)
end
@kernel squared(xs) = begin
    columns = plate(xs) do x
        x .* x
    end
    out = as_matrix(columns)
end
@kernel unchanged(xs) = begin
    columns = plate(xs) do x
        x
    end
    out = as_matrix(columns)
end

@testset "A helper assembles all plate results as columns" begin
    texts = Dict{Any,String}()
    for (m, n) in ((2, 3), (3, 2), (3, 3), (1, 3), (3, 1), (1, 1), (7, 11))
        z = Float64[(-1)^(i+j) * (100i+j) for i in 1:m, j in 1:n]
        w = collect(1.0:n)
        xs = collect.(eachcol(z))
        for (k, expected) in ((views, z), (copies, -z), (rows, permutedims(z)),
                              (unchanged, z), (squared, z .* z))
            packed = k === unchanged || k === squared
            d = packed ? (; xs) : (; z)
            s = emit(k, d)
            @test s.dims == size(expected)
            @test native(k, d) == expected
            @test evaluate(s, packed ? (; xs=flatppl_segments(xs)) : d) == expected
            @test get!(texts, k, s.text) == s.text
        end
        d = (; z, w)
        s = emit(weighted, d)
        @test s.dims == (m,)
        @test count("colstack(", s.text) == 1
        @test get!(texts, weighted, s.text) == s.text
        expected = ifelse.(z .> 0.0, z .* z, -z) * w
        @test native(weighted, d) ≈ expected
        @test evaluate(s, d) ≈ expected
        dz, dw = reverse(z) ./ 7, reverse(w) ./ 3
        dual = evaluate(s, (; z=Slope.(z, dz), w=Slope.(w, dw)))
        slope = ifelse.(z .> 0.0, 2 .* z .* dz, -dz) * w + ifelse.(z .> 0.0, z .* z, -z) * dw
        @test getfield.(dual, :slope) ≈ slope
    end
end

ranges(offsets) = [(offsets[i]+1):offsets[i+1] for i in 1:length(offsets)-1]
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(ranges), args) =
    ReactiveKernelsFlatPPL._FlatPPL.block_ranges(ctx, only(args))
@kernel picked(z, offsets, pick) = begin
    blocks = ranges(offsets)
    columns = plate(pick) do j
        view(z, blocks[j])
    end
    out = choose(columns)
end
@kernel doubled(z, offsets, pick) = begin
    blocks = ranges(offsets)
    columns = plate(pick) do j
        2.0 .* view(z, blocks[j])
    end
    out = choose(columns)
end
@testset "Selected blocks retain their order and view type" begin
    d = (; z=collect(1.0:6), offsets=[0, 2, 4, 6], pick=[2, 3, 1])
    expected = [3.0 5.0 1.0; 4.0 6.0 2.0]
    @test native(picked, d) == expected
    @test evaluate(emit(picked, d), d) == expected
    @test native(doubled, d) == -2 .* expected
    @test evaluate(emit(doubled, d), d) == -2 .* expected
    @test_throws "equal nonempty" emit(picked, (; d..., offsets=[0, 1, 4, 6]))
end

@traceable fallback(xs::AbstractVector) = reduce(hcat, xs)
function fallback(xs::Vector{Vector{Float64}})
    try
        3.0 .* reduce(hcat, xs)
    finally
        nothing
    end
end
@kernel specific(z) = begin
    columns = plate(axes(z, 2)) do j
        z[:, j]
    end
    out = fallback(columns)
end
@kernel other_reduction(z) = begin
    columns = plate(axes(z, 2)) do j
        z[:, j]
    end
    out = reduce(vcat, columns)
end
@testset "Column assembly preserves dispatch and checks the original lengths" begin
    z = ones(2, 3)
    @test_throws "exception handlers" emit(specific, (; z))
    @test_throws "reduce" emit(other_reduction, (; z))
    @test_throws "matrix and vector dimensions" emit(weighted, (; z, w=ones(2)))
    @test_throws "empty input" emit(copies, (; z=zeros(2, 0)))
    @test_throws "empty input" emit(views, (; z=zeros(0, 3)))
    for k in (squared, unchanged)
        @test_throws "empty outer column" emit(k, (; xs=Vector{Float64}[]))
        @test_throws "empty" emit(k, (; xs=[Float64[], Float64[]]))
        # Divisibility of the packed length would accept both of these.
        for xs in ([Float64[], [0.0]], [[1.0], [2.0, 3.0, 4.0]])
            @test_throws "equal nonempty cell lengths" emit(k, (; xs))
        end
    end
end

end
