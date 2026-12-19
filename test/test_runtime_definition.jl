module RuntimeDefinitionTests
using ReactiveKernels, Test
import Enzyme
const RK = ReactiveKernels

# The provider need not import @kernel, and a local value may shadow a global.
module Provider
child(x) = -x
const offset = 1.0
const expansions = Ref(0)
macro touch()
    expansions[] += 1
    :(0.0)
end
end

@kernel twice(x) = 2x
@kernel increment(x) = x + 1

module Children
using ..RuntimeDefinitionTests: twice
export twice
end
module Reader
using ..Children
end

derivative(kernel, x) = only(only(Enzyme.autodiff(
    Enzyme.Reverse, kernel, Enzyme.Active, Enzyme.Active(x))))

# Build, prepare, run and differentiate in a world entered before construction.
function immediate(definition, child, x)
    before = RK._construction_evaluations()
    world = Base.get_world_counter()
    spec = KernelSpec(definition; mod = Provider, bindings = (; child))
    kernel = prepare(spec)
    value = kernel(x)
    @test Base.get_world_counter() == world
    @test RK._construction_evaluations() == before
    (; spec, kernel, value, gradient = derivative(kernel, x))
end

@testset "a runtime definition builds a fresh, composable graph" begin
    addition = :(score(x) = begin
        v = child(x)
        y = v + x
        return y
    end)
    product = :(score(x) = begin
        v = child(x)
        y = v * x
        return y
    end)
    original = copy(addition)
    before = names(Provider; all = true, imported = true)
    a = immediate(addition, twice, 3.0)
    b = immediate(product, increment, 3.0)
    @test (a.value, a.gradient) == (9.0, 3.0)
    @test (b.value, b.gradient) == (12.0, 7.0)
    @test immediate(addition, increment, 3.0).value == 7.0
    @test immediate(product, twice, 3.0).value == 18.0
    @test a.kernel(3.0) == 9.0
    @test derivative(a.kernel, 3.0) == 3.0
    @test a.spec.graph !== b.spec.graph
    @test a.spec.have_names == [:x]
    @test a.spec.want_names == [:y]
    @test prepare(a.spec; want = :v)(3.0) == 6.0
    @test prepare(b.spec; want = :v)(3.0) == 4.0
    @test any(r -> r.source == :(2x), plan(a.spec).recipes)
    @test !any(r -> r.source == :(child(x)), plan(a.spec).recipes)
    @test addition == original
    @test names(Provider; all = true, imported = true) == before
    @test !isdefined(Provider, :score)

    parent = KernelSpec(:(wrapped(u::Float64) = score(u + 1) - u);
                        mod = Provider, bindings = (; score = a.spec))
    @test prepare(parent)(2.0) == 7.0
    @test only(RK.jax_source(parent).functions).name == "kernel"
    @test occursin("kernel", RK.cpp_source(parent))
end

@testset "bindings respect port, lexical and module scope" begin
    definition = :(score(z::T) = begin
        v = child(z)
        y = v + offset + let z = z + 1; z end
        return y
    end)
    build(T, offset) = KernelSpec(definition; mod = Provider,
        bindings = (; T, child = twice, offset, z = 90, v = 80))
    a, b = build(Float64, 0.25), build(Float32, 1.5f0)
    @test a.have_names == b.have_names == [:z]
    @test prepare(a)(3.0) == 10.25
    @test prepare(b)(3f0) == 11.5f0
    @test_throws MethodError prepare(a)(3f0)
    @test_throws MethodError prepare(b)(3.0)
    @test prepare(KernelSpec(:(score(x) = child(x) + offset); mod = Provider))(3.0) == -2
    scoped = :(score(x) = let child = abs; child(x) + Provider.child(x) end)
    @test prepare(KernelSpec(scoped; mod = Provider, bindings = (; child = twice)))(-3.0) == 6
    optional = :(score(x, y = x + delta) = x + y)
    f = prepare(KernelSpec(optional; mod = Provider, bindings = (; delta = 2.0)))
    @test f(3.0) == 8.0
    @test f(3.0, 1.0) == 4.0
    @test RK._runtime_expansion() === nothing
end

@testset "reading or shadowing an import leaves it unbound" begin
    @static if VERSION < v"1.12.0-"
        @test !Base.isbindingresolved(Reader, :twice)
    end
    spec = KernelSpec(:(score(x) = twice(x + 1)); mod = Reader,
                      bindings = (; twice = increment, Vector = 1, undef = 2))
    @test prepare(spec)(3.0) == 5.0
    imported = KernelSpec(:(score(x) = twice(x + 1)); mod = Reader)
    @test prepare(imported)(3.0) == 8.0
    @static if VERSION < v"1.12.0-"
        @test !Base.isbindingresolved(Reader, :twice)
    end
end

@testset "a captured array is read at runtime" begin
    weights = [0.25, 0.75]
    def = :(weighted(xs::Vector{Float64}) = map(i -> weights[i] * xs[i], eachindex(xs)))
    before = RK._construction_evaluations()
    kernel = prepare(KernelSpec(def; mod = Provider, bindings = (; weights)))
    @test kernel([4.0, 8.0]) == [1.0, 6.0]
    empty!(weights)
    @test isempty(kernel(Float64[]))
    append!(weights, ones(32))
    @test kernel(fill(2.0, 32)) == fill(2.0, 32)
    block = prepare(KernelSpec(:(weighted(xs::Vector{Float64}) =
        map(eachindex(xs)) do i; weights[i] * xs[i]; end);
        mod = Provider, bindings = (; weights)))
    @test block([4.0, 8.0]) == [4.0, 8.0]
    @test RK._construction_evaluations() == before
end

@testset "a local child stays inside its lazy arm" begin
    root = KernelSpec(:(root(x) = sqrt(x)); mod = Provider)
    guarded = :(score(x) = x > 0 ? child(x) : -x)
    positive = immediate(guarded, root, 4.0)
    @test (positive.value, positive.gradient) == (2.0, 0.25)
    @test positive.kernel(-4.0) == 4.0
    @test derivative(positive.kernel, -4.0) == -1.0
end

@testset "unsupported runtime syntax never falls back to evaluation" begin
    before = RK._construction_evaluations()
    # RK consumes graph annotations as syntax. Neither a recipe nor a default
    # argument may expand a Julia macro, even when construction is rejected.
    annotated = :(score(x) = begin
        v = @node(x + 1) * x
        return v
    end)
    @test prepare(KernelSpec(annotated; mod = @__MODULE__))(3.0) == 12.0
    for def in (:(score = sin), :(score(x) = begin f(y) = y; return x end),
                :(score(x) = try sqrt(x) catch; x end),
                :(score(x, y = @touch()) = x + y),
                :(score(x) = @touch()), :(score(x::typeof(1.0)) = x + 1))
        @test_throws ArgumentError KernelSpec(def; mod = Provider)
    end
    @test_throws ArgumentError KernelSpec(:(score(x) = try x catch; y end);
                                          mod = Provider, bindings = (; y = 1))
    @test RK._construction_evaluations() == before
    @test iszero(Provider.expansions[])
    @test !isdefined(Provider, :score)
    @test RK._runtime_expansion() === nothing
end
end
