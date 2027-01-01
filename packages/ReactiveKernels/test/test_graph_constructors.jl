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
                :(Core.Expr(:call, :f, Symbol(port), 1)),
                :(Core.Expr(:call, :f, Symbol("x", "y"), 1)),
                :(Other.Expr(:call, Core.GlobalRef(Base, :getindex), Core.QuoteNode(:x), 1)))
        construction = RK._kernel_definition_construction(mod, definition(arg))
        @test RK._construction_plan(mod, construction, (;)) === nothing
    end
    parsed = Meta.parse(string(syntax(1)))
    construction = RK._kernel_definition_construction(mod, definition(parsed))
    @test RK._construction_plan(mod, construction, (; Core = mod)) === nothing
end

module Shadowed
const typeof = identity
const Symbol = identity
end

# A generated port name can print as Symbol("...") inside the selector's
# tuple. The expansion hook sees syntax, the selector sees the rebuilt name.
function named_graph(ports)
    name = only(ports)
    name === Symbol("##selected#1") && return piece
    name === Symbol("##selected#2") && return doubled
    error("unexpected port")
end
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(named_graph), arguments, ::Module)
    port = only(only(arguments).args)
    Meta.isexpr(port, :call, 2) && port.args[2] isa String || return nothing
    named_graph((Symbol(port.args[2]),))
end

@testset "printed symbol arguments use the current build's name" begin
    RK = ReactiveKernels
    mod = @__MODULE__
    cache = RK._KernelConstructors(mod)
    definition(port) = :(generated(x::Vector{Float64}) = begin
        y = named_graph(($port,))(x)
        return sum(y)
    end)
    before = RK._construction_evaluations()
    for (i, expected) in ((1, 7.0), (2, 10.0), (1, 7.0))
        def = Meta.parse(string(definition(QuoteNode(Symbol("##selected#", i)))))
        kernel = prepare(RK._kernel_eval_definition(cache, def))
        @test kernel([2.0, 3.0]) == expected
        @test !occursin("named_graph", string(code_expr(kernel)))
    end
    @test length(cache.thunks) == 1
    @test RK._construction_evaluations() == before

    construction = RK._kernel_definition_construction(mod, definition(:(Symbol("##selected#1"))))
    @test RK._construction_plan(Shadowed, construction, (;)) === nothing
    @test RK._construction_plan(mod, construction, (; Symbol = identity)) === nothing
    @test RK._construction_plan(mod, construction, (;); parameters = (:Symbol,)) === nothing
end

increment_one(x) = x + 1
struct FailingProvider
    reads::Base.RefValue{Int}
end
function Base.getproperty(provider::FailingProvider, name::Symbol)
    getfield(provider, :reads)[] += 1
    throw(ReactiveKernels._UnsupportedConstructor())
end

@testset "a printed function type reads its operand at assembly" begin
    RK = ReactiveKernels
    mod = @__MODULE__
    cache = RK._KernelConstructors(mod)
    def = Meta.parse(string(:(generated(f::$(typeof(increment_one)), x::Int) = begin
        return f(x)
    end)))
    before = RK._construction_evaluations()
    spec = RK._kernel_eval_definition(cache, def)
    @test spec.ports[:f].declaration.type === typeof(increment_one)
    @test prepare(spec)(increment_one, 4) == 5
    construction = RK._kernel_definition_construction(mod, def)
    @test RK._construction_plan(Shadowed, construction, (;)) === nothing
    @test RK._construction_plan(mod, construction, (;); parameters = (:typeof,)) === nothing

    bound = :(generated(f::typeof(provider.fn), x::Int) = f(x))
    for fn in (increment_one, abs)
        spec = KernelSpec(bound; mod, bindings = (; provider = (; fn)))
        @test spec.ports[:f].declaration.type === typeof(fn)
        @test prepare(spec)(fn, -3) == fn(-3)
    end
    reads = Ref(0)
    provider = FailingProvider(reads)
    @test_throws ArgumentError KernelSpec(bound; mod, bindings = (; provider, typeof = identity))
    @test reads[] == 0
    @test_throws RK._UnsupportedConstructor KernelSpec(bound; mod, bindings = (; provider))
    @test reads[] == 1
    @test RK._construction_evaluations() == before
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

@testset "a staged native call reads lifted arguments by their recipe names" begin
    RK = ReactiveKernels
    slot = RK._build_call_expr(RK._KernelBuildCall(1, :vcat, (Any, Any, Any), (Any,)))
    definition = :(pad(xs::Vector{Float64}) = begin
        padded = $slot(-2.0, xs, 3.0)
        return padded
    end)
    constructor = RK._stage_build(@__MODULE__, definition, 1)
    # The caller knows the argument positions but not the generated port names.
    call = Expr(:call, GlobalRef(Base, :vcat), gensym(:operand), :xs, gensym(:operand))
    for xs in ([1.0, 4.0], Float64[])
        spec = RK._replay_build(constructor, @__MODULE__, [(call, vcat)])
        recipe = only(r for r in plan(spec).recipes if length(r.inputs) == 3)
        @test RK._recipe_source_names(recipe) == recipe.source.args[2:end]
        expected = vcat(-2.0, xs, 3.0)
        @test prepare(spec)(xs) == expected

        # The device rebuilds the operation from the recipe's source.
        P, D = RK.Procedures, RK.ProceduresDevice
        p = P.Procedure(:pad; inputs = [:xs => Vector{Float64}], outputs = (:padded,),
                        body = [P.Call(:padded, KernelCallee(spec), :xs)])
        m = D.prepare_device(p, 1; storage = D.storage_needed(p, xs))
        out = zeros(length(expected), 1)
        @test D.launch!(m, [-1], (out,), (reshape(xs, :, 1),)) == [0]
        @test vec(out) == expected
    end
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

    # A callee written with a number of another type is another source (row 0zsffqd).
    chosen(n) = RK._replay_build(c, @__MODULE__, [(Expr(:call, :(choose($n)), :x), increment)])
    for n in (1, 1.0, 1), again in (false, true)
        spec = chosen(n)
        @test c.whole.used == again && occursin("choose($n)", string(source(spec)))
    end
end

@testset "a replay reuses what it kept when a source holds the child kernel" begin
    RK = ReactiveKernels
    slot(i) = RK._build_call_expr(RK._KernelBuildCall(i, :child, (Float64,), (Float64,)))
    definition = :(parent(xs::Vector{Float64}) = begin
        ys = plate(xs) do x
            y::Float64 = $(slot(1))(x)
            y
        end
        zs = plate(ys) do y
            z::Float64 = $(slot(2))(y)
            z
        end
        return zs
    end)
    c = RK._stage_build(@__MODULE__, definition, 2)
    build(a, b) = RK._replay_build(c, @__MODULE__,
        [(Expr(:call, a, :x), a), (Expr(:call, b, :y), b)])
    run(spec) = Base.invokelatest(prepare(spec), [1.0, 3.0])
    sources(spec) = [r.source for r in spec.graph.recipes if r.op isa RK._AuthoredPlateOp]
    held(source) = only(RK._build_source_kernels!(KernelSpec[], source))
    a, b = deepcopy(increment), deepcopy(twice)
    initial = build(a, b)
    kept = c.whole.value
    hit = build(a, b)
    @test c.whole.used && c.whole.value === kept
    # A replay's sources hold the children themselves. So do a kept program's,
    # in expressions of their own.
    for spec in (initial, kept.spec, hit)
        @test held.(sources(spec)) == [a, b]
    end
    @test all(sources(hit) .!== sources(kept.spec))
    foreach(source -> empty!(source.args), sources(hit))
    @test held.(sources(build(a, b))) == [a, b] && c.whole.value === kept
    @test run(initial) == run(build(a, b)) == [4.0, 8.0]

    # An edit or a new child changes the key of the program and of its own
    # cell. The other cell keeps its operation.
    first_cell, second_cell = [memo.value for memo in c.memos]
    b.ports[:z] = b.ports[:x]
    @test run(build(a, b)) == [2.0, 4.0]
    @test c.whole.value !== kept
    @test c.memos[1].value === first_cell && c.memos[2].value !== second_cell
    @test run(build(deepcopy(twice), b)) == [2.0, 6.0]
    @test c.memos[1].value !== first_cell
    @test run(initial) == [4.0, 8.0]

    # The key has the revision of a kernel that only a source holds.
    memo = RK._BuildMemo(1:0, 0, [1], Tuple{Module,Symbol}[])
    args = Any[:($a(x))]
    saved = RK._build_memo_key(memo, args)
    RK._build_own_sources!(saved)
    @test saved[1] !== args[1]
    @test RK._build_memo_same(saved, RK._build_memo_key(memo, args))
    value!(a.graph, :added, Float64)
    @test !RK._build_memo_same(saved, RK._build_memo_key(memo, args))
    # `1` and `1.0` are two keys, since a call may have a method for each (row 0zsffqd). The key is a
    # copy, and an array in the source still matches it.
    key(x) = RK._build_memo_key(memo, Any[x])
    stored = [(k = key(:(f(x, $a))); RK._build_own_sources!(k); k) for a in (1, 1.0, [1.0])]
    for (i, k) in enumerate(stored), (j, a) in enumerate((1, 1.0, [1.0]))
        @test RK._build_memo_same(k, key(:(f(x, $a)))) == (i == j)
    end
    # Any other copy of code copies the kernel in it.
    @test held(RK._deepcopy_code(args[1], IdDict())) !== a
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
    @test plain.cse_key[2].value === plain.op
    @test plain.cse_key[2].value !== recipe(stored.spec).op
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
