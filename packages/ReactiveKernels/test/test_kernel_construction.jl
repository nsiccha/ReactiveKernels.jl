module KernelConstructionTests
import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, Test
const RK = ReactiveKernels

@kernel child(a::Float64, b::Float64) = begin
    total::Float64 = a + 2b
    return total
end

@kernel gain(input::Float64) = begin
    doubled = 2input
    value() = doubled
end

@kernel offset() = begin
    shift(input::Float64) = input + 1
end

@kernel transform(operation, input::Float64) = begin
    value() = operation.shift(input)
end

@kernel shifted = transform(offset)

# Exercise both generator entry points from a function whose world predates
# the build. A world counter alone misses evaluation of a lowered thunk.
function immediate(builder, definition, args)
    count = RK._construction_evaluations()
    world = Base.get_world_counter()
    spec = RK._kernel_eval_definition(builder, definition)
    kernel = prepare(spec)
    value = kernel(args...)
    @test RK._construction_evaluations() == count
    @test Base.get_world_counter() == world
    (; spec, kernel, value)
end

program(k) = RK._program_expression(k.f isa RK._ArrayFunction ? k.f.native : k.f)

@testset "generated definitions build and run without evaluation" begin
    mod = @__MODULE__
    cache = RK._KernelConstructors(mod)
    for (definition, args, expected) in (
            (:(constructed_parent(x::Float64, y::Float64) = begin
                 w = child(x, y)
                 result = w * 2
                 return result
             end), (0.25, 1.5), 6.5),
            (:(constructed_cells(xs::Vector{Float64}, scale::Float64) = begin
                 ys = plate(xs) do x
                     x > 0 ? sqrt(x) * scale : -scale
                 end
                 return ys
             end), ([-1.0, 4.0, 9.0], 0.5), [-0.5, 1.0, 1.5]),
            (:(constructed_walk(xs::Vector{Float64}, weights::Vector{Float64}) = begin
                 ys = scan(xs; init = 0.0) do carry, x
                     value = carry + sum(x * weights[j] for j in eachindex(weights))
                     (value, value)
                 end
                 return ys
             end), ([1.0, 2.0, 3.0], [0.5, -0.25]), [0.25, 0.75, 1.5]))
        fresh = immediate(mod, deepcopy(definition), args)
        first = immediate(cache, deepcopy(definition), args)
        again = immediate(cache, deepcopy(definition), args)
        @test fresh.value == first.value == again.value == expected
        @test fresh.spec.graph !== first.spec.graph
        @test first.spec.graph !== again.spec.graph
        @test !isdefined(mod, definition.args[1].args[1])
        @test isequal(program(first.kernel), program(again.kernel))
    end
end

@testset "spliced objects own the same endpoint graphs as named objects" begin
    mod = @__MODULE__
    cache = RK._KernelConstructors(mod)
    constructed(owner) = :(score(arg::Float64) = $owner(arg).value())
    for (named, spliced, expected) in (
            (constructed(:gain), constructed(gain), 6.0),
            (constructed(:shifted), constructed(shifted), 4.0),
            (:(score(arg::Float64) = offset.shift(arg)),
             :(score(arg::Float64) = $offset.shift(arg)), 4.0))
        reference = KernelSpec(named; mod)
        fresh = KernelSpec(spliced; mod)
        cached = immediate(cache, spliced, (3.0,))
        @test cached.value == prepare(fresh)(3.0) == expected
        @test map(recipe -> recipe.source, plan(cached.spec).recipes) ==
              map(recipe -> recipe.source, plan(reference).recipes)
        @test RK.jax_source(cached.spec).text == RK.jax_source(reference).text
        @test RK.cpp_source(cached.spec) == RK.cpp_source(reference)
    end
    @test immediate(cache, constructed(gain), (5.0,)).value == 10.0
end

# A branch recovered at preparation time reads the free fields of its
# original source. A parameter and a local can shadow fields of that source.
@testset "branch reconstruction binds only free captures" begin
    mod = @__MODULE__
    def = :(arm(x::Float64) = begin
        result = offset + let shadow = x; shadow * x end
        return result
    end)
    entry = RK._kernel_definition_construction(mod, def)
    before = RK._construction_evaluations()
    for offset in (3.0, -4.5)
        spec = RK._kernel_construct(mod, entry, (; offset, shadow = 100.0, x = 20.0))
        @test prepare(spec)(2.0) == offset + 4
    end
    def = :(arm(x::Float64) = sin(x) + cos(root) * x)
    entry = RK._kernel_definition_construction(mod, def)
    for root in (0.25, 0.75)
        spec = RK._kernel_construct(mod, entry, (; root))
        @test prepare(spec)(2.0) == sin(2.0) + cos(root) * 2.0
    end
    def = :(arm(x::Vector{Float64}) = sum([v + offset for v in x if v > cutoff]))
    entry = RK._kernel_definition_construction(mod, def)
    for offset in (3.0, -4.5)
        spec = RK._kernel_construct(mod, entry, (; offset, cutoff = 0.0, v = 100.0))
        @test prepare(spec)([-3., 1., 2.]) == 3 + 2offset
    end
    @test RK._construction_evaluations() == before
end

# An error from an instruction must propagate once. In particular it must
# not be mistaken for an unsupported form and retried through Julia.
struct FailingType
    reads::Base.RefValue{Int}
end
function Base.getindex(t::FailingType)
    t.reads[] += 1
    throw(RK._UnsupportedConstructor())
end

@testset "a failed build does not retry or poison a cached program" begin
    cache = RK._KernelConstructors(@__MODULE__)
    def(t) = :(typed(x::$(Expr(:ref, QuoteNode(t)))) = x + 1)
    reads = Ref(0)
    count = RK._construction_evaluations()
    @test_throws RK._UnsupportedConstructor RK._kernel_eval_definition(cache, def(FailingType(reads)))
    @test reads[] == 1
    @test RK._construction_evaluations() == count
    @test immediate(cache, def(Ref(Float64)), (2.0,)).value == 3.0
end

function generated(cache, definition, args, expected)
    before = RK._construction_evaluations()
    first_world = Base.get_world_counter()
    a = prepare(RK._kernel_eval_definition(cache, deepcopy(definition)))
    b = prepare(RK._kernel_eval_definition(cache, deepcopy(definition)))
    @test RK._construction_evaluations() == before
    @test Base.get_world_counter() == first_world
    @test a(args...) == b(args...) == expected
    @test typeof(a) === typeof(b)
end

@testset "generated closures read values from the enclosing invocation" begin
    cache = RK._KernelConstructors(@__MODULE__)
    for x in ([1., 2., 4.], [3., 6., 1., 8.])
        n = length(x)
        generated(cache, :(lazy(x::Vector{Float64}, n::Int) =
            first(x[n-i] for i in 1:n if i > 0)), (x, n), x[n-1])
        generated(cache, :(filtered(x::Vector{Float64}, cutoff::Int) =
            sum([x[i] for i in eachindex(x) if i > cutoff])), (x, n), 0.0)
        generated(cache, :(nested(x::Vector{Float64}) =
            [x[i] * x[j] for i in eachindex(x) for j in 1:i]),
            (x,), [x[i] * x[j] for i in eachindex(x) for j in 1:i])
        generated(cache, :(rectangular(x::Vector{Float64}, n::Int) =
            [x[i] * x[j] for i in 1:n, j in 1:2]),
            (x, n), [x[i] * x[j] for i in 1:n, j in 1:2])
        generated(cache, :(shadow(x::Vector{Float64}, i::Int) =
            map(i -> map(j -> x[i] + x[j], 1:i), 1:i)),
            (x, n), [[x[i] + x[j] for j in 1:i] for i in 1:n])
        generated(cache, :(let_scope(x::Vector{Float64}, k::Float64) =
            let v = k + 1; map(z -> v * z, x) end), (x, 2.0), 3x)
    end
    generated(cache, :(multimap(x::Vector{Float64}, y::Vector{Float64}, c::Float64) =
        map((a, b) -> a * b + c, x, y)), ([1., 2.], [2., 3.], 2.0), [4., 8.])
    generated(cache, :(product(n::Int, m::Int) =
        sum(i*j for i in 1:n, j in 1:m)), (2, 3), 18)
    generated(cache, :(block(x::Vector{Float64}, c::Float64) =
        sum(x; init = c) do v; v * c; end), ([1., 2.], 2.0), 8.0)
end

@testset "typed recipe closures build and run in the caller's world" begin
    cache = RK._KernelConstructors(@__MODULE__)
    programs = 0
    for xs in (Int[], [2, 1], repeat([1, 2], 64))
        w = [3., 4.]
        generated(cache, :(squares(v::Vector{Int}) = Float64[x^2 for x in v]),
                  (xs,), Float64[x^2 for x in xs])
        generated(cache, :(select(w::Vector{Float64}, xs::Vector{Int}) =
            map((i::Int) -> w[i], xs)), (w, xs), w[xs])
        generated(cache, :(scaled(w::Vector{Float64}, xs::Vector{Int}) =
            map(i -> (local t::Float64; t = 2 * w[i]; t / 2), xs)), (w, xs), w[xs])
        isempty(xs) && (programs = length(cache.thunks))
        @test length(cache.thunks) == programs > 0
    end
end

@testset "Julia-owned scopes and unsupported construction syntax are counted" begin
    cache = RK._KernelConstructors(@__MODULE__)
    # A closure that updates a shared cell retains Julia's lexical scope.
    native = :(running(x::Vector{Float64}, start::Float64) = begin
        result = let total = start
            map(z -> (total += z), x)
        end
        return result
    end)
    for _ in 1:2
        before = RK._construction_evaluations()
        spec = RK._kernel_eval_definition(cache, native)
        @test RK._construction_evaluations() > before
        @test prepare(spec)([2., 3.], 0.25) == [2.25, 5.25]
    end
    typed = :(typed(x::(Vector{T} where T <: AbstractFloat)) = sum(x))
    before = RK._construction_evaluations()
    spec = RK._kernel_eval_definition(cache, typed)
    @test RK._construction_evaluations() > before
    @test prepare(spec)([1.0, 2.0]) == 3.0
end
end
