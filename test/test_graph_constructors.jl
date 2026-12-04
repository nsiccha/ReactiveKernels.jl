module GraphConstructorTests
using ReactiveKernels, Test

@kernel piece(x) = begin
    shifted = x .+ 1
    return shifted
end
graph_source(tag::Symbol) = tag === :piece ? piece : error("unknown graph")
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(graph_source), arguments, mod::Module)
    length(arguments) == 1 && only(arguments) isa QuoteNode || return nothing
    graph_source(only(arguments).value)
end

@kernel model(x) = begin
    y = graph_source(:piece)(x)
    return sum(y)
end

const ordinary_calls = Ref(0)
ordinary_source() = (ordinary_calls[] += 1; identity)
@kernel ordinary(x) = begin
    return ordinary_source()(x)
end

@testset "opt-in static graph constructors compose; other calls stay runtime" begin
    @test ordinary_calls[] == 0
    @test prepare(ordinary)(2.0) == 2.0
    @test ordinary_calls[] == 1
    f = prepare(model)
    @test f([2.0,3.0]) == 7.0
    @test f(Float64[]) == 0.0
    @test !occursin("graph_source", string(code_expr(f)))
    @test any(r -> occursin(".+", string(r.source)), plan(model).recipes)
end
@noinline function child_revision_only()
    child = deepcopy(piece)
    kernel_revision(child), WeakRef(child.graph)
end

@testset "a parent can check the revision of its supplied child" begin
    child = deepcopy(piece)
    saved = kernel_revision(child)
    @test saved == kernel_revision(child)
    @test saved != kernel_revision(deepcopy(child))
    version = child.graph.version
    child.ports[:shifted] = child.ports[:x]
    @test child.graph.version == version
    @test saved != kernel_revision(child)
    changed = kernel_revision(child)
    reverse!(child.port_order)
    @test changed != kernel_revision(child)
    changed = kernel_revision(child)
    push!(child.want_names, :x)
    @test changed != kernel_revision(child)
    changed = kernel_revision(child)
    value!(child.graph, :added, Int)
    @test changed != kernel_revision(child)
    stamp, graph = child_revision_only()
    GC.gc(true)
    @test graph.value === nothing
    @test stamp != saved
end

@testset "reusable constructors preserve authored declarations" begin
    RK = ReactiveKernels
    definition(T) = :(declared(x::$T) = begin
        y::$T = x + x
        return y
    end)
    cache = RK._KernelConstructors(@__MODULE__)
    thunk = nothing
    for T in (Float64, Float32, Float64)
        spec = RK._kernel_eval_definition(cache, definition(T))
        @test length(cache.thunks) == 1
        if thunk !== nothing
            @test only(values(cache.thunks)) === thunk
        end
        thunk = only(values(cache.thunks))
        for (port, role) in ((:x, :input), (:y, :local))
            @test spec.ports[port].declaration.type === T
            @test spec.ports[port].declaration.role === role
        end
        @test Base.invokelatest(prepare(spec), T(1.25)) === T(2.5)
    end

    constructor = RK._stage_build(@__MODULE__, definition(Float64), 0)
    first = RK._replay_build(constructor, @__MODULE__, [])
    second = RK._replay_build(constructor, @__MODULE__, [])
    @test first.graph !== second.graph
    for (port, role) in ((:x, :input), (:y, :local))
        @test first.ports[port] !== second.ports[port]
        @test first.ports[port].declaration.type === Float64
        @test second.ports[port].declaration.type === Float64
        @test first.ports[port].declaration.role === role
        @test second.ports[port].declaration.role === role
    end
    @test Base.invokelatest(prepare(first), 1.25) === 2.5
    @test Base.invokelatest(prepare(second), -0.5) === -1.0
end

end
