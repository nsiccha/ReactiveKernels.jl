module FlatPPLSourceTests

using Test
import ReactiveKernels as RK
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
    @test src.text == "kernel(port1, port2) = port1[port2]"
    @test string(src) == src.text
    @test isempty(src.constants)
    @test src((i="bound.i", x="point.x")) == "kernel(point.x, bound.i)"
    @test RK.flatppl_source(RK.plan(indexed), data).text == src.text
    reversed = RK.flatppl_source(indexed, Dict(pairs(data)); have=(:i, :x), want=:value)
    @test reversed.text == "kernel(port1, port2) = port2[port1]"
    @test reversed(Dict(:x=>"point.x", :i=>"bound.i")) == "kernel(bound.i, point.x)"
    @test_throws "expected one output" RK.flatppl_source(indexed, data; want=(:x, :value))
    @test RK.flatppl_source(indexed, (x=data.x, i=1); want=:value).dims == ()
    @test_throws "missing input" RK.flatppl_source(indexed, (; x=data.x))
    @test_throws "missing FlatPPL expression" src((; x="point.x"))
    @test_throws "expected FlatPPL source text" src(data)
    @test_throws "invalid name" RK.flatppl_source(indexed, data; name="bad name")
    @test_throws "expected a Float64" RK.flatppl_source(indexed, (x=ones(2, 2), i=1))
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
    cells = effects(short, [0.4, -0.2], [2, 1, 2])
    @test cells.dims == (3,)
    @test cells.text == effects(long, ones(5), mod1.(1:61, 5)).text
    @test occursin(".*", cells.text)
    @test_throws "index outside" effects(short, [0.4, -0.2], [2, 3, 2])

    path(x) = RK.flatppl_source(trajectory, (; x, a=0.1, b=0.75))
    @test path(short).dims == (3,)
    @test path(short).text == path(long).text
    @test count("scan(", path(short).text) == 1
    @test_throws "empty scan" path([0.1])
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
    # Native evaluation skips an invalid read. Reject the unsupported
    # branch before emitting an unconditional gather.
    @test RK.prepare(guarded)(x, 0, 0.7) == 0.7
    @test_throws ArgumentError RK.flatppl_source(guarded, (; x, i=0, fallback=0.7))
    @test_throws "empty input" RK.flatppl_source(indexed, (x=Float64[], i=1))
end

end
