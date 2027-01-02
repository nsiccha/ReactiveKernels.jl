using ReactiveKernels
using Test

# Structural graph and plan explanations are distinct from executable code.
# `code_expr` exposes the executable expression without display rewriting.

@kernel display_standard_normal() = begin
    logpdf(z::Float64)::Float64 = -0.5 * log(2π) - 0.5 * z^2
end

@kernel display_location_scale(standard, location::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = exp(log_scale)
    standardized(x::Float64)::Float64 = (x - location) / scale
    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.logpdf(z) - log_scale
    end
end

@kernel display_normal = display_location_scale(display_standard_normal)

@kernel display_model(x::Vector{Float64}, location, scale) = begin
    shifted = location + 1.0
    pointwise = plate(x, shifted, scale) do xi, li, si
        display_normal(li, si).logpdf(xi)
    end
    return sum(pointwise)
end

_display_model_reference(x, location, scale) =
    sum(-0.5 * log(2π) - 0.5 * ((xi - (location + 1.0)) / scale)^2 - log(scale)
        for xi in x)

_has_linenumber(x) = x isa LineNumberNode ||
    x isa Expr && any(_has_linenumber, x.args)

@testset "graph, plan and code display" begin
    graph = kernel_graph(display_model)
    shown = sprint(show, graph)
    listing = sprint(show, MIME"text/plain"(), graph)

    @testset "Graph text listing is structural, not a struct dump" begin
        @test shown == "Graph($(length(ReactiveKernels._value_groups(graph))) values, " *
                       "$(length(graph.recipes)) recipes)"
        @test startswith(listing, "Graph with ")
        @test occursin("\nValues:\n", listing)
        @test occursin("\nRecipes:\n", listing)
        @test occursin("x::Vector{Float64}", listing)
        # A captured source shows as a function of the recipe's own inputs.
        @test occursin("shifted = (location) -> location + 1.0", listing)
        # The authored plate is listed with its scalar body nested beneath it,
        # and the composed endpoint's source is recovered from its definition.
        @test occursin("pointwise = plate(x, shifted, scale)", listing)
        @test occursin("plate body: have (", listing)
        @test occursin("standardized = (x, location, scale) -> (x - location) / scale",
                       listing)
        @test !occursin("Dict{", listing)
        @test !occursin("_KernelSourceOp", listing)
        @test !occursin("RuntimeGeneratedFunction", listing)
        # The listing names every registered recipe exactly once at top level.
        for recipe in graph.recipes
            @test occursin("[$(recipe.id)] ", listing)
        end
    end

    @testset "a source that a package image compiled shows its statements" begin
        source = only(r.op.f for r in graph.recipes if r.op isa ReactiveKernels._KernelSourceOp &&
                      any(v -> v.name === :shifted, r.outputs))
        image = ReactiveKernels._PrecompileWarmFunction(source.companion)
        held = ReactiveKernels._KernelSource{typeof(source.captures),typeof(image),Nothing}(
            source.captures, image, nothing)
        shown = ReactiveKernels._display_object(held)
        @test shown isa Expr
        @test shown == ReactiveKernels._display_object(source)
    end

    @testset "explain and DAG labels read recipe sources" begin
        p = plan(display_model)
        explained = explain(p)
        @test occursin("shifted = (location) -> location + 1.0", explained)
        @test occursin("pointwise = plate(x, shifted, scale)", explained)
        @test !occursin("_KernelSourceOp", explained)
        dot = dot_source(display_model)
        @test occursin("(location) -> location + 1.0", dot)
        @test !occursin("_KernelSourceOp", dot)
        html = sprint(show, MIME"text/html"(), visualize(display_model))
        @test !occursin("_KernelSourceOp", html)
        # Non-source operations keep their established `op(inputs)` lines.
        @test occursin("= sum(pointwise)", explained)
    end

    @testset "code_expr exposes the generated program" begin
        @test !isdefined(ReactiveKernels, :readable_code)
        @test !isdefined(ReactiveKernels, :ReadableCode)
        display_plan = plan(display_model)
        @test code_expr(display_model) isa Expr
        @test code_expr(display_plan) isa Expr
        @test occursin("__callables__", string(code_expr(display_plan)))

        kernel = prepare(display_model)
        xs = [-1.0, 0.5, 2.0]
        @test kernel(xs, 0.2, 1.3) ≈ _display_model_reference(xs, 0.2, 1.3)
        @test code_expr(kernel) === kernel.ast
        visible = Base.remove_linenums!(deepcopy(code_expr(kernel)))
        @test !_has_linenumber(visible)
        @test occursin("__callables__", string(visible))
        @test code_expr(kernel) === kernel.ast
    end

    @testset "the executable expression preserves scopes and eager arguments" begin
        # A plate's function stands in the expression as one object that prints as
        # its code, and preparation compiles it. Here its code takes its place.
        _with_plate_code(x) = x
        _with_plate_code(x::ReactiveKernels._PlateProgram) = _with_plate_code(x.ast)
        _with_plate_code(x::Expr) = Expr(x.head, map(_with_plate_code, x.args)...)
        @kernel display_rebind_child(rows, vals) = begin
            cells = plate(rows) do r
                y = vals[r]
                sum(y)
            end
            return cells
        end
        @kernel display_rebind_parent(rows::Vector{Vector{Int}}, y::Vector{Float64}) = begin
            g = display_rebind_child(rows, y)
            t = sum(y) .+ g
            return t
        end
        rebind = prepare(display_rebind_parent)
        rendered_rebind = Core.eval(@__MODULE__, _with_plate_code(code_expr(rebind)))
        rows = [[1, 2], [3]]
        ys = [1.0, 2.0, 4.0]
        @test Base.invokelatest(rendered_rebind, rebind.constants, rebind.callables, rows, ys) ==
              rebind(rows, ys) == [10.0, 11.0]

        @kernel display_arm_child(x::Float64, s::Float64) = begin
            r::Float64 = s > 0 ? log(x) : -Inf
            return r
        end
        @kernel display_arm_parent(u::Vector{Float64}, s::Float64) = begin
            q::Float64 = display_arm_child(u[1] * 2.0, s)
            return q
        end
        arm = prepare(display_arm_parent)
        rendered_arm = Core.eval(@__MODULE__, _with_plate_code(code_expr(arm)))
        @test Base.invokelatest(rendered_arm, arm.constants, arm.callables, [2.0], -1.0) ==
              arm([2.0], -1.0) == -Inf
        @test_throws BoundsError Base.invokelatest(rendered_arm, arm.constants, arm.callables,
                                                  Float64[], -1.0)
        @test_throws BoundsError arm(Float64[], -1.0)
    end

    @testset "line-number removal does not rewrite or mutate code" begin
        source = quote
            y = 2x
            f(z) = z + y
            f(y)
        end
        original = deepcopy(source)
        visible = Base.remove_linenums!(deepcopy(source))
        @test source == original
        @test _has_linenumber(source)
        @test !_has_linenumber(visible)
        @test visible == Base.remove_linenums!(deepcopy(original))
    end

    @testset "empty graph" begin
        @test sprint(show, Graph()) == "Graph(0 values, 0 recipes)"
        @test sprint(show, MIME"text/plain"(), Graph()) ==
              "Graph with 0 values and 0 recipes\nValues:\nRecipes: (none)"
    end
end

# The public structural inspection contract: `recipe_kind` classifies a
# recipe and `recipe_inventory` walks plate and scan bodies recursively. One
# source authority is defined here and replayed from its printed form.
const INVENTORY_SOURCE = raw"""
@kernel inventory_groups(groups, scale::Float64) = begin
    group_total = plate(groups) do observations
        pointwise = plate(observations) do observation
            -log(scale) - 0.5 * (observation / scale)^2
        end
        sum(pointwise)
    end
    total = sum(group_total)
    return total
end
@kernel inventory_path(xs, gain) = begin
    updates = scan(xs; init = 0.0) do carry, x
        next = carry + x * gain
        (next, next)
    end
    return updates
end
@kernel inventory_panel(x, gain) = begin
    totals = plate(eachcol(x)) do xs
        history = inventory_path(xs, gain)
        sum(history)
    end
    total = sum(totals)
    return total
end
@kernel inventory_calls(f, x::Float64) = begin
    y = f(x)
    z = y + x
end
const INVENTORY_OFFSET = 1.5
@kernel inventory_arguments(f, x::Float64, h::Float64) = begin
    y = f(x, x, 4h * x, 3; scale = h / 2, offset = INVENTORY_OFFSET)
end
"""
Core.eval(@__MODULE__, Meta.parseall(INVENTORY_SOURCE))

# Julia keeps a local that it finds assigned more than once in a shared cell, and an
# equation that computes with it reads it on every evaluation.
function inventory_reassigned(c)
    kernel = @kernel inventory_reassigned_kernel(f, x::Float64) = begin
        y = f(2c * x, c > 0 ? x : -x, c, sum([c * i for i in 1:2]); scale = c + x)
        z = (2c * x, c > 0 ? x : -x, c, sum([c * i for i in 1:2]), c + x)
    end
    kernel, value -> (c = value)
end
function inventory_unassigned()
    local c
    kernel = @kernel inventory_unassigned_kernel(f, x::Float64) = begin
        y = f(2c, x > 0 ? x : c)
    end
    kernel, value -> (c = value)
end
function inventory_reassigned_function(g)
    kernel = @kernel inventory_reassigned_function_kernel(f, x::Float64) = begin
        y = f(g(x), 2g(x))
    end
    kernel, value -> (g = value)
end
function inventory_kept(c)
    @kernel inventory_kept_kernel(f, x::Float64) = begin
        y = f(2c * x)
    end
end

_structure(program) = [(entry.kind, entry.depth) for entry in recipe_inventory(program)
                       if entry.kind !== :ordinary]
_body(entry) = entry.kind === :plate ? plate_body(entry.recipe) : scan_body(entry.recipe)

@testset "recipe kinds and the recursive structural inventory" begin
    groups = [[0.2, 0.7], Float64[], [-1.2]]
    x = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    # Each column contributes the sum of its running totals of `x * gain`.
    panel_reference(x, gain) = sum(sum(cumsum(column .* gain)) for column in eachcol(x))

    @testset "recipe_kind classifies every recipe" begin
        recipes = kernel_graph(inventory_panel).recipes
        @test all(in((:plate, :scan, :ordinary)), recipe_kind.(recipes))
        panel_plate = only(filter(recipe -> recipe_kind(recipe) === :plate, recipes))
        body = plate_body(panel_plate).recipes
        @test count(recipe -> recipe_kind(recipe) === :scan, body) == 1
        @test recipe_kind(only(filter(recipe -> recipe.outputs[1].name === :total, recipes))) ===
              :ordinary
    end

    @testset "a called input, and the recipe a plan chose" begin
        g = kernel_graph(inventory_calls)
        named(name) = only(recipe for recipe in g.recipes if recipe.outputs[1].name === name)
        @test calls_input(named(:y)) && !calls_input(named(:z))
        @test [v.name for v in named(:y).inputs] == [:f, :x]
        p = plan(inventory_calls)
        @test selected_recipe(p, port(inventory_calls, :y)) === named(:y)
        @test call_arguments(named(:y)) == [port(inventory_calls, :x)]
        @test_throws "reads a recipe that calls an input" call_arguments(named(:z))
        given = call_arguments(only(filter(calls_input, kernel_graph(inventory_arguments).recipes)))
        @test given[1] === port(inventory_arguments, :x) && given[2] === given[1] && given[4] === 3
        @test Set(v.name for v in inputs(given[3])) == Set((:h, :x)) && prepare(given[3])(0.5, 2.0) == 4 * 0.5 * 2.0
        @test first(given[5]) === :scale && prepare(last(given[5]))(0.5) == 0.25
        @test first(given[6]) === :offset && prepare(last(given[6]))() == INVENTORY_OFFSET
        @test selected_recipe(p, port(inventory_calls, :x)) === nothing
        @test canon_id(g, port(inventory_calls, :y).id) isa ValueId
        @test [entry.recipe for entry in recipe_inventory(g)] == g.recipes
        @test [entry.recipe for entry in recipe_inventory(p)] == p.recipes
        @test [v.name for v in inputs(inventory_calls)] == [:f, :x]
    end

    @testset "an argument reads a local that is assigned again" begin
        arguments(spec) = call_arguments(only(filter(calls_input, kernel_graph(spec).recipes)))
        value(a::Pair) = value(last(a))
        value(a) = prepare(a)
        run(p, x) = isempty(inputs(p)) ? p() : p(x)
        program, set = inventory_reassigned(2.0)
        whole = prepare(program; have = (:x,), want = :z)
        given = map(value, arguments(program))
        @test Tuple(run(p, 3.0) for p in given) == whole(3.0) == (12.0, 3.0, 2.0, 6.0, 5.0)
        set(-1.0)
        @test Tuple(run(p, 3.0) for p in given) == whole(3.0) == (-6.0, -3.0, -1.0, -3.0, 2.0)
        # One that is asked for now reads the same local.
        later = map(value, arguments(program))
        set(0.5)
        @test Tuple(run(p, 3.0) for p in later) == whole(3.0) == (3.0, 3.0, 0.5, 1.5, 3.5)

        # A branch whose arms do not read the local keeps its type.
        @test Base.promote_op(given[2], Float64) === Float64

        program, set = inventory_unassigned()
        given = map(value, arguments(program))
        @test_throws UndefVarError given[1]()
        @test given[2](1.0) == 1.0
        @test_throws UndefVarError given[2](-1.0)
        set(4)
        @test given[1]() == 8 && given[2](-1.0) == 4

        program, set = inventory_reassigned_function(sin)
        given = map(value, arguments(program))
        @test [p(0.5) for p in given] == [sin(0.5), 2sin(0.5)]
        set(cos)
        @test [p(0.5) for p in given] == [cos(0.5), 2cos(0.5)]

        source(spec) = recipe_source(only(kernel_graph(spec).recipes))
        argument = first(arguments(first(inventory_reassigned(2.0))))
        @test source(argument).body == :(2c * x) && source(argument).captures == (; c = 2.0)
        @test source(argument).reassigned == [:c] && source(argument).names == [:x]
        kept = only(arguments(inventory_kept(2.0)))
        @test source(kept).captures == (; c = 2.0) && isempty(source(kept).reassigned)
        @test prepare(kept)(3.0) === 12.0
    end

    @testset "entries are depth-first, with depth and parent" begin
        for program in (inventory_groups, kernel_graph(inventory_groups),
                        plan(inventory_groups), prepare(inventory_groups))
            @test _structure(program) == [(:plate, 0), (:plate, 1)]
        end
        for program in (inventory_panel, kernel_graph(inventory_panel),
                        plan(inventory_panel), prepare(inventory_panel))
            @test _structure(program) == [(:plate, 0), (:scan, 1)]
            entries = recipe_inventory(program)
            @test entries isa Vector
            for (index, entry) in enumerate(entries)
                @test entry.kind === recipe_kind(entry.recipe)
                if entry.parent == 0
                    @test entry.depth == 0
                else
                    @test entry.parent < index
                    @test entries[entry.parent].kind !== :ordinary
                    @test entries[entry.parent].depth == entry.depth - 1
                end
                # A plate or scan is followed by exactly its body's recipes.
                entry.kind === :ordinary && continue
                @test [child.recipe for child in entries if child.parent == index] ==
                      _body(entry).recipes
            end
        end
    end

    @testset "bound data and printed-source replay keep the structure" begin
        bound_panel = prepare(inventory_panel; bound = (; x))
        @test _structure(bound_panel) == [(:plate, 0), (:scan, 1)]
        @test bound_panel(0.5) ≈ panel_reference(x, 0.5)
        bound_groups = prepare(inventory_groups; bound = (; groups))
        @test _structure(bound_groups) == [(:plate, 0), (:plate, 1)]

        replay = Module(gensym(:InventoryReplay))
        Core.eval(replay, :(using ReactiveKernels))
        printed = join((sprint(Base.show_unquoted, definition)
                        for definition in Meta.parseall(INVENTORY_SOURCE).args
                        if !(definition isa LineNumberNode)), "\n")
        Core.eval(replay, Meta.parseall(printed))
        replayed_panel = getfield(replay, :inventory_panel)
        replayed_groups = getfield(replay, :inventory_groups)
        @test _structure(replayed_panel) == [(:plate, 0), (:scan, 1)]
        @test _structure(replayed_groups) == [(:plate, 0), (:plate, 1)]
        replayed_bound = prepare(replayed_panel; bound = (; x))
        @test _structure(replayed_bound) == [(:plate, 0), (:scan, 1)]
        @test replayed_bound(0.5) ≈ panel_reference(x, 0.5)
    end

    @testset "the inventory only reads its argument" begin
        graph = kernel_graph(inventory_panel)
        recipes = copy(graph.recipes)
        version = graph.version
        listing = sprint(show, MIME"text/plain"(), graph)
        recipe_inventory(graph)
        @test graph.recipes == recipes
        @test graph.version == version
        @test sprint(show, MIME"text/plain"(), graph) == listing
        # The listing renders the same walk: one line per inventory entry plus
        # one body header per plate or scan.
        @test occursin("    scan body: have (", listing)
        recipe_lines = filter(line -> occursin(r"^\s*\[-?\d+\] ", line),
                              split(listing, '\n'))
        @test length(recipe_lines) == length(recipe_inventory(graph))
    end
end

# The scale is a formal of its own, so the endpoint's caller cannot prove the
# argument types and the program keeps the call's check.
@kernel display_checked_total(x::Float64, scale) = begin
    return 2.0 * display_normal(0.0, scale).logpdf(x)
end

# A sibling called in a lazy arm is captured as a prepared child, and here the
# arm is a graph of its own that the program's operation holds.
@kernel display_tailed(scale::Float64) = begin
    tail(x::Float64)::Float64 = log(scale) * x
    logpdf(x::Float64)::Float64 = x > 0 ? tail(x) : -Inf
end
@kernel display_lazy_child(x::Float64, scale) = begin
    lp = scale > 0 ? display_tailed(scale).logpdf(x) : -Inf
    return lp
end

@kernel display_chain(x::Float64, n::Float64) = begin
    return 0 <= x < n ? 1.0 : 2.0
end
module DisplayOperators
⪯(a, b) = a <= b
end
using .DisplayOperators: ⪯
@kernel display_other_chain(x::Float64, n::Float64) = begin
    return 0 ⪯ x ⪯ n ? 1.0 : 2.0
end

# Julia prints `x'` as `var"#x#op1"'` where `x` has a generated name. It reads
# that back as an error, or, as in a sum of two, as another program.
@kernel display_adjoint(x::Vector{Float64}, beta::Vector{Float64}) = begin
    effects::Matrix{Float64} = x .* beta'
    return sum(effects)
end
@kernel display_adjoint_product(x::Vector{Float64}, y::Vector{Float64}) = begin
    product::Float64 = x' * y
    return product
end
@kernel display_adjoint_twice(m::Matrix{Float64}, y::Vector{Float64}) = begin
    product::Vector{Float64} = m'' * y
    return sum(product)
end
@kernel display_adjoint_cells(x::Vector{Float64}, y::Vector{Float64}) = begin
    products = plate(x) do xi
        scaled::Vector{Float64} = xi .* y
        scaled' * y
    end
    return sum(products)
end
@kernel display_adjoint_sum(x::Vector{Float64}, y::Vector{Float64}) = begin
    rows::Matrix{Float64} = x' .+ y'
    return sum(rows)
end
module DisplayAdjoint
using ReactiveKernels
const var"'" = x -> 10 .* x
@kernel display_own_adjoint(x::Vector{Float64}, y::Vector{Float64}) = begin
    scaled::Vector{Float64} = x' .+ y
    return sum(scaled)
end
end
using .DisplayAdjoint: display_own_adjoint

@kernel display_constant() = begin
    unit::Float64 = 1.0
    return unit
end

_display_embedded(x) = Any[]
_display_embedded(node::QuoteNode) = Any[node.value]
_display_embedded(ex::Expr) = reduce(vcat, map(_display_embedded, ex.args); init = Any[])
_display_parse_error(x) = x isa Expr &&
    (x.head in (:error, :incomplete) || any(_display_parse_error, x.args))
_display_text(program) = string(Base.remove_linenums!(deepcopy(program)))
_display_parses(text) = !_display_parse_error(Meta.parseall(text))
# The names read back from a program's text. One with a quote or a space in it is
# a stretch of the text that Julia took for a name.
_display_names!(names, x) = names
_display_names!(names, x::Symbol) = push!(names, x)
_display_names!(names, x::Expr) = foldl(_display_names!, x.args; init = names)
_display_misread(text) = filter(name -> occursin(r"[\"\s]", String(name)),
                                _display_names!(Set{Symbol}(), Meta.parseall(text)))

@testset "the text of a program is Julia syntax" begin
    @testset "$name" for (name, kernel, args, expected) in (
            ("a checked call", display_checked_total, (0.3, 2.0),
             2 * (-0.5 * log(2π) - 0.5 * 0.15^2 - log(2.0))),
            ("a prepared child in a lazy arm", display_lazy_child, (0.3, 2.0), log(2.0) * 0.3),
            ("a chained comparison", display_chain, (0.3, 2.0), 1.0),
            ("a chain of another module's operator", display_other_chain, (0.3, 2.0), 1.0))
        prepared = prepare(kernel)
        @test prepared(args...) ≈ expected
        for program in (code_expr(plan(kernel)), code_expr(prepared))
            @test _display_parses(_display_text(program))
        end
    end
    x, y, m = [1.0, 2.0], [3.0, 4.0], [1.0 2.0; 3.0 4.0]
    @testset "$name" for (name, kernel, args, expected) in (
            ("an adjoint", display_adjoint, (x, y), sum(x .* y')),
            ("a product with an adjoint", display_adjoint_product, (x, y), x' * y),
            ("an adjoint of an adjoint", display_adjoint_twice, (m, y), sum(m * y)),
            ("a sum of two adjoints", display_adjoint_sum, (x, y), sum(x' .+ y')),
            ("an adjoint in a plate", display_adjoint_cells, (x, y),
             sum(xi * (y' * y) for xi in x)),
            # `'` is the function the kernel's own module gives that name.
            ("another module's adjoint", display_own_adjoint, (x, y), sum(10 .* x .+ y)))
        prepared = prepare(kernel)
        @test prepared(args...) ≈ expected
        for program in (code_expr(plan(kernel)), code_expr(prepared))
            text = _display_text(program)
            @test _display_parses(text)
            @test isempty(_display_misread(text))
        end
    end
    @test prepare(display_lazy_child)(0.3, -1.0) == -Inf
    @test prepare(display_chain)(2.0, 2.0) == prepare(display_other_chain)(3.0, 2.0) == 2.0
    @test occursin("0 <= var\"#x#op1\" < var\"#n#op1\"",
                   _display_text(code_expr(plan(display_chain))))

    # A call inside an expression gives its result a generated name. The check
    # of its arguments used to print that name, whose `#` began a comment. The
    # values a call computes order the plan; the program holds none.
    for program in (code_expr(plan(display_checked_total)),
                    code_expr(prepare(display_checked_total)))
        checks = filter(f -> f isa ReactiveKernels._AuthoredCallCheck,
                        _display_embedded(program))
        @test !isempty(checks) && all(check -> isempty(check.body), checks)
    end
    @test_throws MethodError prepare(display_checked_total)(0.3, 2) # still checked

    # A name Julia cannot read bare prints as `var"…"`, as in a typed local.
    @test repr(value(:x, Float64)) == "x::Float64"
    @test repr(value(Symbol("##value#1"), Float64)) == "var\"##value#1\"::Float64"
    @test repr(value(Symbol("lp.scale"), Vector{Float64})) ==
          "var\"lp.scale\"::Vector{Float64}"
    argument(name) = repr(ReactiveKernels._AuthoredInputCheck{Float64,name}())
    @test argument(:x) == "@kernel argument :x::Float64"
    @test argument(Symbol("##value#1")) == "@kernel argument Symbol(\"##value#1\")::Float64"
    # The kernels a program can hold.
    @test startswith(repr(display_chain), "KernelSpec(x, n -> ")
    @test startswith(repr(display_constant), "KernelSpec(() -> ")
    for kernel in (display_chain, prepare(display_chain),
                   display_constant, prepare(display_constant))
        @test _display_parses("f($(repr(kernel)), 1)")
    end
end
