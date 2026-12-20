# A runtime helper (`compile_helper`) that calls another helper, or a kernel
# with keywords or defaults, runs both through the same methods: the wrapper's
# call, its keyword body and `_kernel_signature_invoke`. Julia's inference took
# that for unbounded recursion and widened the inner call, so the outer helper
# inferred `Any` unless the inner one had been inferred before. A helper calling
# a bound `KernelSpec` inferred `Any` in either order, because the call looked
# the kernel up at run time (snag `a-compiled-helpe-940f14ec`).
module NestedHelperInferenceTests
using ReactiveKernels, Enzyme, Test
using DifferentiationInterface: AutoEnzyme
const RK = ReactiveKernels
const HV = Vector{Float64}
const STRICT = (; type_stability = :error, type_stability_level = :all)

module Provider end

helper(def; bindings...) = compile_helper(def; mod = Provider, bindings = (; bindings...))
kernel(def; bindings...) = KernelSpec(def; mod = Provider, bindings = (; bindings...))

# A fresh Enzyme interpreter cache: cold for every method here, whatever native
# inference holds (as in `test_nested_source_inference.jl`).
cold() = Enzyme.Compiler.Interpreter.EnzymeInterpreter(
    VERSION >= v"1.11.0-DEV.1552" ? gensym(:nested_helper_inference) :
        Enzyme.Compiler.GPUCompiler.CodeCache(),
    nothing, Base.get_world_counter(), false, false, false)
cold_type(f, types) = only(Base.code_typed(f, types; interp = cold(), optimize = false))[2]
native_type(f, types) = only(Base.return_types(f, types))

# The number `c` in each source gives every case helpers of its own types, which
# nothing has inferred before.
add(c) = helper(:(add(x) = x .+ offset .+ $c); offset = 0.25)

@testset "a helper calling a helper infers whichever is inferred first" begin
    scaled(inner) = helper(:(scaled(x, a) = inner(x .* a)); inner)
    xs = [1.0, -2.0]

    outer = scaled(add(10.0))
    @test native_type(outer, (HV, Float64)) === HV
    @test cold_type(outer, (HV, Float64)) === HV
    @test (@inferred outer(xs, 2.0)) == 2 .* xs .+ 10.25

    inner = add(20.0)
    outer = scaled(inner)
    @test native_type(inner, (HV,)) === HV
    @test native_type(outer, (HV, Float64)) === HV
    @test (@inferred outer(xs, 2.0)) == 2 .* xs .+ 20.25

    # Two builds of one source share their types and keep their own values.
    again = scaled(helper(:(add(x) = x .+ offset .+ 10.0); offset = -1.0))
    @test typeof(again) === typeof(scaled(add(10.0)))
    @test (@inferred again(xs, 2.0)) == 2 .* xs .+ 9.0
    @test isempty(@inferred again(Float64[], 2.0))
    @test xs == [1.0, -2.0]
end

@testset "deeper calls, keywords, defaults and callbacks" begin
    xs = [1.0, -2.0]
    chain = add(30.0)
    for level in 1:4
        chain = helper(:(chain(x) = inner(x) .* $(30.0 + level)); inner = chain)
    end
    @test native_type(chain, (HV,)) === HV
    @test chain(xs) == (xs .+ 30.25) .* 31.0 .* 32.0 .* 33.0 .* 34.0

    twice = helper(:(twice(x) = inner(inner(x))); inner = add(40.0))
    @test native_type(twice, (HV,)) === HV
    @test twice(xs) == xs .+ 80.5

    keyword = helper(:(inner(x; s = 2.0) = x .* s .+ 50.0))
    outer = helper(:(outer(x, a; s = a) = inner(x; s) .+ inner(x)); inner = keyword)
    @test native_type(outer, (HV, Float64)) === HV
    @test outer(xs, 3.0) == 5 .* xs .+ 100.0
    @test (@inferred outer(xs, 3.0; s = 1.0)) == 3 .* xs .+ 100.0

    square = helper(:(square(x) = x^2 + 60.0))
    default = helper(:(default(x, a = square(2.0)) = x .* a); square)
    @test native_type(default, (HV,)) === HV
    @test default(xs) == 64.0 .* xs
    square = helper(:(square(x) = x^2 + 61.0))
    total = helper(:(total(xs, a) = sum(x -> square(x) * a, xs; init = 0.0)); square)
    @test native_type(total, (HV, Float64)) === Float64
    @test total(xs, 2.0) == 2 * (5.0 + 2 * 61.0)
    @test total(Float64[], 2.0) == 0.0
end

@testset "a helper holds the kernel it calls prepared" begin
    xs = [1.0, -2.0]
    child(c) = kernel(:(child(x::Vector{Float64}) = begin
        out = x .+ $c
        return out
    end))
    spec = child(70.0)
    outer = helper(:(outer(x, a) = child(x .* a)); child = spec)
    @test native_type(outer, (HV, Float64)) === HV
    @test outer(xs, 2.0) == 2 .* xs .+ 70.0 == spec(2 .* xs)
    @test_throws MethodError outer(xs, 2.0, 3.0)

    cell = kernel(:(cell(x::Float64) = begin
        out = x^2 + 71.0
        return out
    end))
    dotted = helper(:(dotted(xs) = cell.(xs)); cell)
    @test native_type(dotted, (HV,)) === HV
    @test dotted(xs) == [72.0, 75.0]
    inside = helper(:(inside(xs) = sum(x -> cell(x), xs)); cell)
    @test native_type(inside, (HV,)) === Float64
    @test inside(xs) == 147.0

    # Defaults and keywords of the child apply as in its own call.
    weighted = kernel(:(weighted(x::Vector{Float64}, s::Float64 = 3.0; t::Float64 = s) = begin
        out = x .* s .+ t
        return out
    end))
    for (body, expected) in ((:(weighted(x)), 3 .* xs .+ 3.0),
                             (:(weighted(x, 2.0)), 2 .* xs .+ 2.0))
        f = helper(:(f(x) = $body); weighted)
        @test native_type(f, (HV,)) === HV
        @test f(xs) == expected == prepare(weighted)(xs, (body.args[3:end])...)
    end

    # Any other read of the name sees the graph itself.
    view = helper(:(view(x) = (child(; want = :out), child(x))); child = spec)
    graph, value = view(xs)
    @test graph isa KernelSpec && graph.graph === spec.graph
    @test value == xs .+ 70.0
    passed = helper(:(passed(f) = f(child)); child = spec)
    @test passed(identity) === spec
    shadowed = helper(:(shadowed(x) = let child = abs
        child(x)
    end); child = spec)
    @test shadowed(-2.0) == 2.0
end

@testset "strict preparation and reverse of nested helpers" begin
    xs = [1.0, -2.0]
    child = kernel(:(child(x::Vector{Float64}) = begin
        out = x .^ 2 .+ 80.0
        return out
    end))
    leaf = helper(:(leaf(x) = child(x) .* offset .+ 81.0); child, offset = 0.5)
    outer = helper(:(outer(x, a) = leaf(x .* a)); leaf)
    spec = kernel(:(program(x::Vector{Float64}, a::Float64) = begin
        mu = outer(x, a)
        total = sum(mu)
        return total
    end); outer)
    program = prepare(spec; STRICT...)
    reference(x, a) = sum(((x .* a) .^ 2 .+ 80.0) .* 0.5 .+ 81.0)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(program, backend, xs, 2.0; active = :a, STRICT...)
    for (x, a) in ((xs, 2.0), (collect(-3.0:4.0), -0.5), (Float64[], 1.0))
        @test (@inferred program(x, a)) ≈ reference(x, a)
        value, gradient = ad_value_and_gradient(ad, x, a)
        @test value ≈ reference(x, a)
        @test only(gradient) ≈ a * sum(abs2, x)
    end
    @test xs == [1.0, -2.0]
end

@testset "the recursion relation covers every wrapper method" begin
    relation = RK._source_call_recursion_well_founded
    inner = add(90.0)
    outer = helper(:(outer(x) = inner(x)); inner)
    I, O = typeof(inner), typeof(outer)
    invoke = typeof(RK._kernel_signature_invoke)
    @test relation(nothing, nothing, Tuple{I,HV}, Tuple{O,HV})
    @test relation(nothing, nothing, Tuple{invoke,I,Tuple{HV},@NamedTuple{}},
                   Tuple{invoke,O,Tuple{HV},@NamedTuple{}})
    # The same helper again, and a helper holding its caller, keep Julia's limit.
    @test !relation(nothing, nothing, Tuple{I,HV}, Tuple{I,Vector{Int}})
    @test !relation(nothing, nothing, Tuple{O,HV}, Tuple{I,HV})
    if hasfield(Method, :recursion_relation)
        marked = reduce(vcat, (RK._signature_call_methods(T)
                               for T in (RK._CompiledHelper, RK._KernelSignatureCallable)))
        @test length(marked) == 6
        append!(marked, methods(RK._kernel_signature_invoke))
        @test all(method -> method.recursion_relation === relation, marked)
    end
end
end
