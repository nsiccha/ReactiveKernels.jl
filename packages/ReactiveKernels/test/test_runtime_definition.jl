module RuntimeDefinitionTests
import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, Test
using StaticArrays: SA, SMatrix, MMatrix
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

@testset "typed runtime callbacks preserve the primal and reverse derivative" begin
    definition = :(score(x::Float64, n::Int) = let
        w = Float64[x*i for i in 1:n]
        sum(map((i::Int) -> let
            local z::Float64
            z = w[i]
            z*z
        end, eachindex(w)))
    end)
    before = RK._construction_evaluations()
    kernel = prepare(KernelSpec(definition; mod = Provider); type_stability = :error)
    x = 1.5
    for n in (0, 3, 64)
        @test kernel(x, n) == sum(abs2, x .* (1:n))
        dx, _ = only(Enzyme.autodiff(Enzyme.Reverse, kernel, Enzyme.Active,
                                    Enzyme.Active(x), Enzyme.Const(n)))
        @test dx == 2x * sum(abs2, 1:n)
    end
    @test RK._construction_evaluations() == before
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

@testset "type bindings in runtime plates and callbacks" begin
    strict = (; type_stability = :error, type_stability_level = :all)
    def = :(total(xs::Vector{Float64}) = begin
        terms = plate(eachindex(xs)) do i
            origin = T(0.0)
            point = T(xs[i])
            (point - origin)^2
        end
        return sum(terms)
    end)
    build(T) = prepare(kernel_from_expr(def; mod = @__MODULE__, bindings = (; T)); strict...)
    kernel = build(Float64)
    single = build(Float32)
    backend = RK.DifferentiationInterface.AutoEnzyme(mode = Enzyme.Reverse)
    ad = prepare_ad(kernel, backend, [1.0, 2.0]; active = :xs, strict...)
    reference(xs) = sum(abs2, xs)
    for xs in (Float64[], [3.0], [-4.0, 7.0], collect(-8.0:8.0))
        @test (@inferred kernel(xs)) === reference(xs)
        @test (@inferred single(xs)) === reference(Float32.(xs))
        value, gradient = ad_value_and_gradient(ad, xs)
        @test value === reference(xs)
        @test gradient == only(Enzyme.gradient(Enzyme.Reverse, reference, xs))
    end

    # A nested callback captures the type again when the recipe runs.
    mapped = :(mapped(xs::Vector{Float64}) = map(x -> T(x + offset), xs))
    bindings = (; T = Float32, offset = 0.25)
    f = prepare(KernelSpec(mapped; mod = Provider, bindings); strict...)
    ys = @inferred f([1.0, 2.0])
    @test ys isa Vector{Float32}
    @test ys == Float32[1.25, 2.25]
end

@testset "applying parameters to a locally captured type" begin
    function build(M)
        @kernel row(x::Float64) = M{1,2}(x, x + 1)
    end
    for M in (SMatrix, MMatrix)
        spec = build(M)
        kernel = prepare(spec; type_stability = :error)
        result = @inferred kernel(2.0)
        @test result isa M{1,2,Float64,2}
        @test result == [2.0 3.0]

        # Source emitters still see the type and the original constructor.
        op = only(r.op for r in spec.graph.recipes if r.op isa RK._KernelSourceOp)
        _, body, captures = RK.Emission.operation_body(error, op.f)
        @test only(values(captures)) === M
        @test Meta.isexpr(body, :call) && body.args[1] == Expr(:curly, only(keys(captures)), 1, 2)
    end
end

@testset "a scan applies parameters to a captured type" begin
    strict = (; type_stability = :error, type_stability_level = :all)
    definition = :(running(xs::Vector{Float64}) = begin
        path = scan(xs; init = 0.0) do carry, x
            updated = if x < 0
                carry - x
            else
                only(M{1,2}(x, 1.0) * V[x, carry])
            end
            (updated, updated)
        end
        return sum(path)
    end)
    bindings = (; M = SMatrix, V = SA)
    spec = kernel_from_expr(definition; mod = @__MODULE__, bindings)
    kernel = prepare(spec; strict...)
    backend = RK.DifferentiationInterface.AutoEnzyme(mode = Enzyme.Reverse)
    ad = prepare_ad(kernel, backend, [1.0, -2.0]; active = :xs, strict...)
    for xs in (Float64[], [3.0], [-4.0, 7.0], collect(-8.0:8.0))
        total = sum(cumsum(map(x -> x < 0 ? -x : x^2, xs)))
        @test (@inferred kernel(xs)) === total
        value, gradient = ad_value_and_gradient(ad, xs)
        @test value === total
        @test gradient == [(length(xs) - i + 1) * (xs[i] < 0 ? -1.0 : 2xs[i])
                           for i in eachindex(xs)]
    end
end

@testset "a recipe's nested function assigns its own locals" begin
    weights, offset = [0.25, 0.75], 10.0
    build(def) = KernelSpec(def; mod = Provider, bindings = (; weights, offset))
    before = RK._construction_evaluations()
    for (def, expected) in (
            (:(f(xs::Vector{Float64}) = map(eachindex(xs)) do i; y = weights[i]; y * xs[i]; end),
             [1.0, 6.0]),
            (:(f(xs::Vector{Float64}) = [begin y = 2v; y += 1; y end for v in xs]), [9.0, 17.0]),
            # A recipe's own local, and one that hides a binding.
            (:(f(xs::Vector{Float64}) = let s = sum(xs); m = s / 2; map(v -> v - m, xs) end),
             [-2.0, 2.0]),
            (:(f(xs::Vector{Float64}) = map(v -> begin offset = 2v; offset end, xs) .+ offset),
             [18.0, 26.0]))
        kernel = prepare(build(def); type_stability = :error, type_stability_level = :all)
        @test (@inferred kernel([4.0, 8.0])) == expected
    end
    @test RK._construction_evaluations() == before
    for def in (:(f(xs::Vector{Float64}) = let s = 0.0; map(v -> (s += v), xs) end),
                :(f(xs::Vector{Float64}) = let s = 0.0; g = v -> v + s; s = 1.0; map(g, xs) end))
        @test_throws ArgumentError build(def)
    end
end

@testset "end inside a function in brackets is that of the brackets" begin
    w, q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 4, 5, 2, 1, 1]
    m = reshape(collect(1.0:6.0), 2, 3)
    for (body, expected) in (
            (:(sum(w[[end - i for i in 1:4]])), sum(w[2:5])),
            (:(sum(w[[getindex(q, end - i) for i in 1:4]])), sum(w[q[2:5]])),
            (:(w[maximum(getindex(q, end - i) for i in 1:4)]), w[maximum(q[2:5])]),
            (:(sum(w[map(i -> getindex(q, end - i), 1:4)])), sum(w[q[2:5]])),
            (:(sum(w[[begin + i for i in 0:1]])), sum(w[1:2])),
            (:(sum(w[[q[end - i] for i in 0:1]])), sum(w[q[7:8]])),
            (:(sum(w[[q[1:end][i] for i in 1:2]])), sum(w[q[1:2]])),
            (:(sum(m[1, [end - i for i in 0:1]]) + m[[end - i for i in 0:0], 2][1]), sum(m[1, 2:3]) + m[2, 2]),
            (:(sum(m[[end - i for i in 0:1], end])), sum(m[:, 3])),
            (:(sum(w[[w[[end - j for j in 0:i]][end] > 0 ? end - i : 1 for i in 1:2]])), sum(w[4:5])))
        definition = :(ends(w::Vector{Float64}, q::Vector{Int}, m::Matrix{Float64}) = $body)
        kernel = kernel_from_expr(definition; mod = @__MODULE__)
        @test prepare(kernel; have = (:w, :q, :m))(w, q, m) ≈ expected
    end
    # Such a function reads the array, so one that is assigned again after the function is
    # created, or that a `let` in it hides, is refused as with `lastindex(z)` written out.
    # Of `end` and `begin` themselves Julia has no last index.
    for (body, message) in ((:(begin z = w; s = z[(f = (i -> end - i); f(0))]; z = q[1:2]; s + f(0) end), "Julia"),
                            (:(sum(held[map(i -> (let; held = q; held[1] * 0; end) + end - i, 0:1)])), "Julia"),
                            (:(w[end[map(i -> end - i, 0:0)[1]]]), "`end` not defined"),
                            (:(w[begin[maximum(begin for i in 0:0)]]), "`begin` not defined"))
        definition = :(ends(w::Vector{Float64}, q::Vector{Int}) = $body)
        @test_throws message prepare(kernel_from_expr(definition; mod = @__MODULE__, bindings = (; held = copy(w))))(w, q)
    end
    squares = prepare(kernel_from_expr(:(squares(w::Vector{Float64}) = sum(w[[end - i for i in 1:4]] .^ 2)); mod = @__MODULE__))
    slope = zero(w)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(squares), Enzyme.Active, Enzyme.Duplicated(copy(w), slope))
    @test slope ≈ [0.0; 2 .* w[2:5]; 0.0]
end

# Several results of one call in a kernel that is called per element.
@testset "a comprehension calls a kernel that takes a call apart" begin
    pair(x) = (x + 1, 2x)
    split = KernelSpec(:(split(x) = begin; p, q = pair(x); r = p * q; end); mod = Provider, bindings = (; pair))
    before = RK._construction_evaluations()
    for def in (:(f(xs) = [split(x) for x in xs]), :(f(xs) = xs[1] > 0 ? [split(x) for x in xs] : xs))
        @test prepare(KernelSpec(def; mod = Provider, bindings = (; split)))([1.0, 2.0]) == [4.0, 12.0]
    end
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

@kernel reference_child(data, gain) = begin
    values = ReactiveKernels.scan(data; init = 0.0) do carry, value
        next = carry + gain * value
        (next, next)
    end
    locations() = values
end

@kernel reference_entry(data, gain) = begin
    values = reference_child(data, gain).locations()
    return values
end

function immediate_object(definition, adapter, data, gain)
    before = RK._construction_evaluations()
    world = Base.get_world_counter()
    child = kernel_from_expr(definition; mod = @__MODULE__)
    entry = kernel_from_expr(adapter; mod = Provider, bindings = (; child))
    kernel = prepare(entry)
    values = kernel(data, gain)
    total = prepare(kernel_from_expr(:(total(data, gain) = sum(entry(data, gain)));
                                 mod = Provider, bindings = (; entry)))
    @test Base.get_world_counter() == world
    @test RK._construction_evaluations() == before
    gradient = only(Enzyme.autodiff(Enzyme.Reverse, total, Enzyme.Active,
                                    Enzyme.Const(data), Enzyme.Active(gain)))
    (; child, entry, values, gradient)
end

@testset "kernel_from_expr splices a runtime object's endpoint in the same world" begin
    definition = :(accumulated(data, gain) = begin
        values = ReactiveKernels.scan(data; init = 0.0) do carry, value
            next = carry + gain * value
            (next, next)
        end
        locations() = values
    end)
    adapter = :(entry(data, gain) = begin
        values = child(data, gain).locations()
        return values
    end)
    data = [1.0, 2.0, 3.0]
    result = immediate_object(definition, adapter, data, 0.5)
    @test result.entry isa KernelSpec
    @test result.values == prepare(reference_entry)(data, 0.5) == [0.5, 1.5, 3.0]
    @test result.gradient == (nothing, 10.0)
    @test prepare(result.child.locations)(data, 0.5) == result.values
    @test !isdefined(@__MODULE__, :accumulated)
    @test !isdefined(Provider, :entry)
    @test_throws ArgumentError KernelSpec(definition; mod = @__MODULE__)
end

@testset "runtime object captures are per build, distinct from child ports" begin
    definition = :(scaled(input) = begin
        base = input * scale
        value() = base + offset
        function shifted(delta)
            value() + delta
        end
    end)
    make(scale, offset) = kernel_from_expr(definition; mod = Provider, bindings = (; scale, offset))
    first_object = make(2.0, 3.0)
    second_object = make(4.0, 5.0)
    @test prepare(second_object.value)(2.0) == 13.0
    @test prepare(first_object.value)(2.0) == 7.0
    @test prepare(first_object.shifted)(2.0, 4.0) == 11.0
    wrapper = kernel_from_expr(:(wrapper(source, input) = begin
        output() = source.value(input) + offset
    end); mod = Provider, bindings = (; offset = 10.0))
    @test prepare(wrapper(first_object).output)(2.0) == 17.0
    @test prepare(wrapper(second_object).output)(2.0) == 23.0
    @test !isdefined(Provider, :scaled)
end

@testset "a runtime endpoint reads other endpoints as the macro's does" begin
    inverse = kernel_from_expr(:(shift(loc) = begin
        shifted(x) = x - loc
        inv(shifted, z) = z + loc
        back(p) = inv(shifted, p)
        lazy(p) = p > 0 ? inv(shifted, p) : 0.0
    end); mod = Provider)
    @test prepare(inverse.back)(1.0, 5.0) == 6.0
    @test prepare(inverse.lazy)(1.0, 5.0) == 6.0
    @test prepare(inverse.lazy)(1.0, -5.0) == 0.0

    child = kernel_from_expr(:(child(x, gain) = begin
        scaled = gain * x
        value() = scaled
    end); mod = Provider)
    parent = kernel_from_expr(:(parent(x, gain) = begin
        moved = x + 1.0
        twice() = 2 * child(moved, gain).value()
        sibling() = twice() + moved
        plus(delta) = scale * moved + delta
        guarded(delta) = delta > 0 ? plus(2 * delta) + twice() : moved
    end); mod = Provider, bindings = (; child, scale = 3.0))
    @test prepare(parent.twice)(3.0, 2.0) == 16.0
    @test prepare(parent.sibling)(3.0, 2.0) == 20.0
    # A callee read inside a branch is prepared once per build and captured.
    @test prepare(parent.guarded)(3.0, 2.0, 1.0) == 30.0
    @test prepare(parent.guarded)(3.0, 2.0, -1.0) == 4.0
end

@kernel reference_cells(data, gain) = plate(data) do value
    scaled = gain * value
    scaled * scaled + 1.0
end
@kernel reference_steps(data, gain) = scan(data; init = 0.0) do carry, value
    scaled = gain * value
    next = carry + scaled * scaled + 1.0
    (next, next)
end

# Build every definition in a world entered before construction.
function immediate_kernels(definitions; mod, bindings)
    before = (Base.get_world_counter(), RK._construction_evaluations())
    kernels = map(d -> prepare(kernel_from_expr(d; mod, bindings)), definitions)
    @test (Base.get_world_counter(), RK._construction_evaluations()) == before
    kernels
end

@testset "runtime plates and scans call bound graphs and object endpoints" begin
    square = KernelSpec(:(square(value) = value * value); mod = Provider)
    child = kernel_from_expr(:(child(value, gain) = begin
        scaled = gain * value
        shifted() = scaled * scaled + 1.0
    end); mod = Provider)
    bindings = (; square, child)
    cells = (:(cells(data, gain) = plate(data) do value
                 square(gain * value) + 1.0
             end),
             :(cells(data, gain) = plate(data) do value
                 child(value, gain).shifted()
             end))
    steps = (:(steps(data, gain) = scan(data; init = 0.0) do carry, value
                 next = carry + square(gain * value) + 1.0
                 (next, next)
             end),
             :(steps(data, gain) = scan(data; init = 0.0) do carry, value
                 next = carry + child(value, gain).shifted()
                 (next, next)
             end))
    kernels = map((cells, steps)) do definitions
        immediate_kernels(definitions; mod = @__MODULE__, bindings)
    end
    data = [1.0, 2.0, 3.0]
    total(kernel, data, gain) = sum(kernel(data, gain))
    gradient(kernel) = last(only(Enzyme.autodiff(Enzyme.Reverse, total, Enzyme.Active,
        Enzyme.Const(kernel), Enzyme.Const(data), Enzyme.Active(2.0))))
    for (reference, group) in zip((reference_cells, reference_steps), kernels)
        expected = prepare(reference)
        for kernel in group
            @test kernel(data, 2.0) == expected(data, 2.0)
            @test gradient(kernel) == gradient(expected)
        end
    end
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
    for definition in (:(score(input) = begin output() = @touch() end),
                       :(score(input) = begin base = @touch(); output() = base end),
                       :(score(input) = begin output() = try input catch; 0 end end))
        @test_throws ArgumentError kernel_from_expr(definition; mod = Provider)
    end
    @test RK._construction_evaluations() == before
    @test iszero(Provider.expansions[])
    @test !isdefined(Provider, :score)
    @test RK._runtime_expansion() === nothing
end
end
