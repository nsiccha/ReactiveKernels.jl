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

@kernel doubled(x) = x .* 2
function selected_graph(tag, ports)
    ports == (:x,) || error("unexpected graph boundary")
    tag == 2 ? doubled : piece
end
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(selected_graph), arguments, mod::Module)
    length(arguments) == 2 || return nothing
    tag, ports = arguments
    tag isa Int && Meta.isexpr(ports, :tuple) && all(a -> a isa QuoteNode, ports.args) ||
        return nothing
    selected_graph(tag, Tuple(a.value for a in ports.args))
end

@testset "generated definitions splice the selected graph on each build" begin
    RK = ReactiveKernels
    cache = RK._KernelConstructors(@__MODULE__)
    select = GlobalRef(@__MODULE__, :selected_graph)
    before = RK._construction_evaluations()
    world = Base.get_world_counter()
    # Change a literal while keeping all authored names (the expansion
    # fingerprint includes even a quoted symbol).
    for (tag, expected) in ((1, 7.0), (2, 10.0), (1, 7.0))
        def = :(generated(x::Vector{Float64}) = begin
            y = ($select($tag, (:x,)))(x)
            return sum(y)
        end)
        kernel = prepare(RK._kernel_eval_definition(cache, def))
        @test kernel([2.0, 3.0]) == expected
        @test !occursin("selected_graph", string(code_expr(kernel)))
    end
    @test length(cache.thunks) == 1
    calls = ordinary_calls[]
    def = :(deferred(x::Float64) = ordinary_source()(x))
    kernel = prepare(RK._kernel_eval_definition(cache, def))
    @test ordinary_calls[] == calls
    @test kernel(2.0) == 2.0
    @test ordinary_calls[] == calls + 1
    @test RK._construction_evaluations() == before
    @test Base.get_world_counter() == world
end

# The selector reads the index from a reconstructed piece of syntax. The
# expansion hook sees the same index as a literal in the constructor call.
function syntax_graph(arguments)
    expr = only(arguments)
    index = last(expr.args)
    isequal(expr, Expr(:call, GlobalRef(Base, :getindex), QuoteNode(:x), index)) ||
        error("unexpected graph argument")
    selected_graph(index, (:x,))
end
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(syntax_graph), arguments, ::Module)
    tuple = only(arguments)
    Meta.isexpr(tuple, :tuple, 1) || return nothing
    expr = only(tuple.args)
    Meta.isexpr(expr, :call, 5) && last(expr.args) isa Int || return nothing
    selected_graph(last(expr.args), (:x,))
end

@testset "printable syntax is assembled from each build's operands" begin
    RK = ReactiveKernels
    mod = @__MODULE__
    select = GlobalRef(mod, :syntax_graph)
    definition(arg) = :(generated(x::Vector{Float64}) = begin
        y = ($select(($arg,)))(x)
        return sum(y)
    end)
    ref = GlobalRef(Core, :GlobalRef)
    quote_node = GlobalRef(Core, :QuoteNode)
    expr = GlobalRef(Core, :Expr)
    syntax(i) = :($expr(:call, $ref(Base, :getindex), $quote_node(:x), $i))
    readers = (identity, Meta.parse ∘ string)
    before = RK._construction_evaluations()
    world = Base.get_world_counter()
    for readback in readers
        cache = RK._KernelConstructors(mod)
        for (i, expected) in ((1, 7.0), (2, 10.0), (1, 7.0))
            def = definition(readback(syntax(i)))
            kernel = prepare(RK._kernel_eval_definition(cache, def))
            @test kernel([2.0, 3.0]) == expected
            @test kernel(Float64[]) == 0.0
            @test !occursin("syntax_graph", string(code_expr(kernel)))
        end
        @test length(cache.thunks) == 1
    end
    @test RK._construction_evaluations() == before
    @test Base.get_world_counter() == world

    # Opting in the selector does not opt in arbitrary nested calls or
    # a different binding with the same spelling as a Core constructor.
    for arg in (:(Core.Expr(:call, ordinary_source(), Core.QuoteNode(:x), 1)),
                :(Other.Expr(:call, Core.GlobalRef(Base, :getindex), Core.QuoteNode(:x), 1)))
        construction = RK._kernel_definition_construction(mod, definition(arg))
        @test RK._construction_plan(mod, construction, (;)) === nothing
    end
    parsed = Meta.parse(string(syntax(1)))
    construction = RK._kernel_definition_construction(mod, definition(parsed))
    @test RK._construction_plan(mod, construction, (; Core = mod)) === nothing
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
    kept = constructor.whole.value
    @test kept isa RK._KeptProgram && !constructor.whole.used
    second = RK._replay_build(constructor, @__MODULE__, [])
    @test constructor.whole.used && constructor.whole.value === kept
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

@kernel increment(x::Float64) = begin
    z::Float64 = x + 1
    return z
end
@kernel twice(x::Float64) = begin
    z::Float64 = x * 2
    return z
end
check_argument(x) = nothing

@testset "a staged call copies its own values and checks and follows the current child" begin
    RK = ReactiveKernels
    slot = RK._build_call_expr(RK._KernelBuildCall(1, :child, (Float64,), (Float64,)))
    # An untyped actual needs the inlined child's argument check. Its body
    # determines which calls must run after the check.
    definition = :(parent(x) = begin
        z = $slot(x)
        out = z + 1
        return out
    end)
    c = RK._stage_build(@__MODULE__, definition, 1)
    build(child, name=:child) = RK._replay_build(c, @__MODULE__, [(Expr(:call, name, :x), child)])
    child = deepcopy(increment)
    first = build(child)
    kept = c.whole.value
    second = build(child)
    @test kept isa RK._KeptProgram && c.whole.used && c.whole.value === kept
    @test isempty(intersect(keys(first.graph.values), keys(second.graph.values)))
    for spec in (first, kept.spec, second)
        g = spec.graph
        calls = filter(c -> c.f isa RK._AuthoredCallCheck, g.checks)
        @test !isempty(calls)
        @test all(c -> haskey(g.values, c.input), calls)
        @test all(v -> haskey(g.values, v.id), v for c in calls for v in c.f.body)
        @test all(v -> !(v isa Value) || haskey(g.values, v.id), v for c in calls for v in c.args)
    end
    prepared = prepare(second)
    @test Base.invokelatest(prepared, 3.0) == 5.0
    @test_throws MethodError Base.invokelatest(prepared, 3)
    extra = value!(second.graph, :extra, Float64)
    RK.add!(second.graph, second.ports[:out] => extra, identity)
    RK.input_check!(second, :x, check_argument, :x)
    third = build(child)
    @test length(third.graph.recipes) == length(first.graph.recipes) < length(second.graph.recipes)
    @test length(third.graph.checks) == length(first.graph.checks) < length(second.graph.checks)
    @test length(third.graph.values) == length(first.graph.values) < length(second.graph.values)
    @test c.whole.value === kept

    # The source of a call and its child revision are independent key parts.
    build(child, :other)
    @test c.whole.value !== kept && !c.whole.used
    build(child, :other)
    before_edit = c.whole.value
    child.ports[:z] = child.ports[:x]
    edited = build(child, :other)
    @test c.whole.value !== before_edit && !c.whole.used
    @test Base.invokelatest(prepare(edited), 3.0) == 4.0
    @test Base.invokelatest(prepare(build(twice, :other)), 3.0) == 7.0
    @test Base.invokelatest(prepare(first), 3.0) == 5.0
end

@testset "a local plate source edit leaves the replay key intact" begin
    RK = ReactiveKernels
    slot = RK._build_call_expr(RK._KernelBuildCall(1, :child, (Float64,), (Float64,)))
    definition = :(parent(xs::Vector{Float64}) = begin
        zs = plate(xs) do x
            z::Float64 = $slot(x)
            z
        end
        return zs
    end)
    c = RK._stage_build(@__MODULE__, definition, 1)
    build() = RK._replay_build(c, @__MODULE__, [(:(child(x)), increment)])
    source(spec) = only(r.source for r in spec.graph.recipes if r.op isa RK._AuthoredPlateOp)
    initial = build()
    kept = c.whole.value
    original = deepcopy(source(initial))
    empty!(source(initial).args)
    hit = build()
    @test c.whole.used && c.whole.value === kept
    @test source(hit) == source(kept.spec) == original
    @test source(hit) !== source(kept.spec)
    @test Base.invokelatest(prepare(hit), [1.0, 3.0]) == [2.0, 4.0]
end

captured_total(w) = @kernel begin
    total = sum(w)
end

@testset "composition distinguishes the captures of copied operations" begin
    RK = ReactiveKernels
    w = [1.0]
    part = RK.rename(captured_total(w), :total => :a)
    original = compose(part, part)
    copied = IdDict{Any,Nothing}(w => nothing)
    kept = RK._build_program_kept(original, copied, IdDict{Any,Nothing}())
    a, b = RK._build_memo_copy(kept), RK._build_memo_copy(kept)
    recipe(spec) = only(spec.graph.recipes)
    for spec in (original, kept.spec, a, b)
        r = recipe(spec)
        @test r.cse_key isa RK._KernelProvenanceKey
        @test r.cse_key.captures === RK._kernel_provenance_captures(r.op)
    end
    @test recipe(a).cse_key !== recipe(b).cse_key
    RK._kernel_provenance_captures(recipe(b).op).w[1] = 2.0
    both = compose(a, RK.rename(b, :a => :b))
    @test Base.invokelatest(prepare(both; have = Symbol[], want = (:a, :b))) == (1.0, 2.0)

    # Composition uses the operation itself to distinguish plain callables.
    graph = Graph()
    total = value!(graph, :total, Float64)
    RK.add!(graph, () => total, let data = w
        () -> sum(data)
    end)
    raw = RK.KernelSpec(graph, Dict{Symbol,Value}(:total => total), [:total], Symbol[], [:total])
    stored = RK._build_program_kept(compose(raw, raw), copied, IdDict{Any,Nothing}())
    plain = recipe(RK._build_memo_copy(stored))
    @test plain.cse_key[2] === plain.op
    @test plain.cse_key[2] !== recipe(stored.spec).op
end

@testset "a staged declaration reads a changed type binding" begin
    RK = ReactiveKernels
    types = Module(gensym(:Types))
    Core.eval(types, :(Scalar = Float64))
    scalar = GlobalRef(types, :Scalar)
    c = RK._stage_build(@__MODULE__, :(bound(x::$scalar) = begin
        y::$scalar = x + x
        return y
    end), 0)
    build() = RK._replay_build(c, @__MODULE__, [])
    original = build()
    kept = c.whole.value
    @test build().ports[:x].declaration.type === Float64
    @test c.whole.used && c.whole.value === kept
    Core.eval(types, :(Scalar = Float32))
    updated = build()
    @test !c.whole.used && c.whole.value !== kept
    @test original.ports[:y].declaration.type === Float64
    @test updated.ports[:y].declaration.type === Float32
    @test Base.invokelatest(prepare(updated), 1.5f0) === 3.0f0
end

end
