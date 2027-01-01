include("test_native_broadcast.jl")
include("test_native_concat.jl")
include("test_native_mul.jl")

module AuthoringScopeFixture
using ..ReactiveKernels

const GLOBAL_OFFSET = 4.0
helper(x) = x + GLOBAL_OFFSET
withkw(tagged; property = 0.0) = tagged.shadow

function make_spec(local_offset)
    @kernel begin
        x::Float64
        shadow::Float64
        label::Float64
        property::Float64
        y::Float64 = helper(x) + local_offset +
            sum(shadow for shadow in (1.0, 2.0)) +
            sum(map(label -> label + 1.0, (1.0, 2.0)))
        tagged::NamedTuple{(:shadow,),Tuple{Float64}} = (; shadow = y)
        selected::Float64 = tagged.shadow
        kw::Float64 = withkw(tagged; property = 99.0)
        return (selected, kw)
    end
end
end

module AuthoringNameCollisionFixture
using ..ReactiveKernels

const Dict = :shadowed
const Symbol = :shadowed

make_module_spec() = @kernel begin
    x::Int
    y::Int = x + 1
    return y
end

function make_local_spec(Dict, Symbol)
    @kernel begin
        x::Int
        y::Int = x + 2
        return y
    end
end
end

module AuthoringForwardFixture
using ..ReactiveKernels

const x = 40

qualified_global() = @kernel begin
    x::Int
    y::Int = AuthoringForwardFixture.x + 2
    return y
end
end

module AuthoringComputedCalleeFixture
struct CallableSource
    calls::Base.RefValue{Int}
end

mutable struct Box
    value::Int
end

function Base.getproperty(source::CallableSource, name::Symbol)
    name === :op || return getfield(source, name)
    getfield(source, :calls)[] += 1
    identity
end
end

module AuthoringNestedKernelFixture
using ..ReactiveKernels

@kernel qualified_piece(x::Float64) = begin
    y::Float64 = x + 1
    return y
end

@kernel qualified_sum(x::Float64, y::Float64) = begin
    total::Float64 = x + y
    return total
end

# A two-output child bound at module scope, so a caller's macro expansion can
# resolve it and lift `qualified_pair(x)[1]` out of a larger expression.
@kernel qualified_pair(x::Float64) = begin
    shifted::Float64 = x + 1
    squared::Float64 = abs2(shifted)
    return (shifted, squared)
end
end

module AuthoringLoweredCallFixture
const exp_alias = Base.exp
mutable_exp = Base.exp
end

module AuthoringChangingCallBindingFixture
using ReactiveKernels
call = Base.exp
@kernel before(x::Float64) = begin
    a::Float64 = call(x)
    return a
end
call = Base.sin
@kernel after(x::Float64) = begin
    b::Float64 = sin(x)
    return b
end
end

module AuthoringCapturedCallBindingFixture
using ReactiveKernels
@traceable call(x) = x + 1
function make_before()
    call = AuthoringCapturedCallBindingFixture.call
    spec = @kernel begin
        x::Float64
        a::Float64 = call(x)
        return a
    end
    call = x -> x + 2
    spec
end
@kernel after(x::Float64) = begin
    b::Float64 = call(x)
    return b
end
end

module AuthoringShadowedCallIdentityFixture
using ReactiveKernels
const call = Base.exp
function make_before()
    call = Base.sin
    @kernel begin
        x::Float64
        a::Float64 = call(x)
        return a
    end
end
@kernel after(x::Float64) = begin
    b::Float64 = Base.sin(x)
    return b
end
end

module AuthoringKeywordFixture
using ReactiveKernels
@traceable weighed(a; k, l = 0.0) = a + 10k + 100l
@kernel child(a; k, l = 0.0) = result = a + 10k + 100l
const REST = (; l = 3.0)
# One statement as a kernel's and as Julia's own.
as_kernel(statement) = prepare(@eval @kernel $(gensym(:joined))(a, b, c) = begin
    r = $(deepcopy(statement))
end)
as_julia(statement) = @eval (a, b, c) -> $statement
end

@testset "keyword argument evaluation order" begin
    as_kernel, as_julia = AuthoringKeywordFixture.as_kernel, AuthoringKeywordFixture.as_julia
    # A comma puts init before the generator's iterator. A semicolon puts it
    # after. The array and its alias belong to this statement.
    for call in (:(sum(init = (v[1] = a; 1.0), (3x for x in 2 .* u))),
                 :(sum((3x for x in 2 .* u); init = (v[1] = a; 1.0))))
        body = :(begin v = [1.0, 2.0]; u = v; $call + v[1] end)
        kernel, plain = as_kernel(body), as_julia(body)
        for x in (2.0, -0.5)
            @test Base.invokelatest(kernel, x, 0.0, 0.0) == Base.invokelatest(plain, x, 0.0, 0.0)
        end
    end
    for (call, error) in ((:(sum(init = sqrt(a), (x for x in b[1:3]))), DomainError),
                          (:(sum((x for x in b[1:3]); init = sqrt(a))), BoundsError))
        for f in (as_julia(call), as_kernel(call))
            @test_throws error Base.invokelatest(f, -0.5, [1.0], 0.0)
        end
    end
    # A bare name can be read later than a computation. Keep assignments in
    # the caller's scope, including through splats and a local default.
    for call in (:(weighed(k = (v = b; a), 2v; l = v)),
                 :(weighed(k = v, 2v, l = (v = b; c))),
                 :(weighed(k = v, l = (v += b; c), a)),
                 :(weighed(k = v, l = (let t = b; v = t; end; c), a)),
                 :(weighed(k = (v = b; a), (2v,)...; REST...)),
                 :(weighed((v,)..., k = (v = b; a), ()...; l = v)),
                 :(weighed(l = (v = b; a), 2v; k = v, REST...)),
                 :(weighed(k = (v = b; a), v)),
                 :(sum(init = (v = b; a), [2v]) do x; 3x; end),
                 :(begin g(p = 2v; k, l = p) = p + 10k + 100l; g(k = (v = b; a), 2v) end))
        body = :(begin v = a; result = $call; (result, v) end)
        @test Base.invokelatest(as_kernel(body), 1.0, 2.0, 3.0) ==
              Base.invokelatest(as_julia(body), 1.0, 2.0, 3.0)
    end
    # The assignment hides an input. Passing arguments to a child kernel as
    # separate recipes would lose the assignment between arguments.
    for call in (:(weighed(2a; k = (a = b; c))), :(weighed(k = (a = b; c), 2a)),
                 :(weighed(k = (a = b; c), a)), :(weighed((a = b; c); k = a)),
                 :(weighed(k = (a += b; c), a)), :(weighed(k = (let t = b; a = t; end; c), a)))
        plain = Base.invokelatest(as_julia(call), 1.0, 2.0, 3.0)
        for name in (:weighed, :child)
            kernel = as_kernel(Expr(:call, name, call.args[2:end]...))
            @test Base.invokelatest(kernel, 1.0, 2.0, 3.0) == plain
        end
    end
end

function _authoring_chunk_capture_expr(recipe_count)
    capture = :original_read_indices
    statements = Any[:(x::Int)]
    for index in 1:recipe_count
        output = Symbol(:chunked_y_, index)
        push!(statements, Expr(:(=), output,
                               :(x + sum($capture) + $index)))
    end
    push!(statements, Expr(:return, Symbol(:chunked_y_, recipe_count)))
    kernel = Expr(:macrocall,
                  GlobalRef(ReactiveKernels, Symbol("@kernel")),
                  LineNumberNode(0), Expr(:block, statements...))
    Expr(:let, Expr(:(=), capture, QuoteNode((1, 2, 3))), kernel)
end

function _authoring_count_chunk_forms(ex)
    ex isa Expr || return (named = 0, direct = 0)
    named = ex.head === :(=) && length(ex.args) == 2 &&
            ex.args[1] isa Symbol &&
            occursin("kernel_expand_chunk", string(ex.args[1])) &&
            ex.args[2] isa Expr && ex.args[2].head === :->
    direct = ex.head === :call && length(ex.args) == 1 &&
             ex.args[1] isa Expr && ex.args[1].head === :-> &&
             ex.args[1].args[1] == Expr(:tuple)
    nested = map(_authoring_count_chunk_forms, ex.args)
    (
        named = Int(named) + sum((part.named for part in nested); init = 0),
        direct = Int(direct) + sum((part.direct for part in nested); init = 0),
    )
end

@testset "Declarative kernel authoring" begin
    @testset "large authored captures keep direct chunk scopes" begin
        source = _authoring_chunk_capture_expr(51)
        expanded = macroexpand(@__MODULE__, source)
        forms = _authoring_count_chunk_forms(expanded)
        @test forms == (named = 0,
                        direct = cld(51, ReactiveKernels._KERNEL_EXPAND_CHUNK))

        captured = Core.eval(@__MODULE__, expanded)
        @test length(kernel_graph(captured).recipes) == 51
        @test prepare(captured)(4) == 61

        operation = first(kernel_graph(captured).recipes).op
        source_function = operation.f
        @test source_function.companion !== nothing
        @test ReactiveKernels.RuntimeGeneratedFunctions.generated_callfunc(
            source_function.companion, source_function.captures, 4,
        ) == 11
    end

    @testset "generator definitions build without binding a name" begin
        # Program generators (RKPPL `build_kernel`) assemble the same spec
        # as `@kernel`, including definitions with several recipe groups.
        count = 3 * ReactiveKernels._KERNEL_EXPAND_CHUNK + 1
        statements = Any[Expr(:(=), Symbol(:gen_y_, index),
                              :(x + sum(gen_offsets) + $index)) for index in 1:count]
        definition = :(gen_model(x::Int) = begin
            $(statements...)
            return $(Symbol(:gen_y_, count))
        end)
        generated = Module(gensym(:GeneratedDefinition))
        Core.eval(generated, :(using ReactiveKernels; const gen_offsets = (1, 2, 3)))
        before = ReactiveKernels._construction_evaluations()
        spec = ReactiveKernels._kernel_eval_definition(generated, definition)
        @test ReactiveKernels._construction_evaluations() == before
        @test spec isa KernelSpec
        @test !isdefined(generated, :gen_model)
        @test length(kernel_graph(spec).recipes) == count
        @test Base.invokelatest(prepare(spec), 4) == 4 + 6 + count

        authored = Module(gensym(:AuthoredDefinition))
        Core.eval(authored, :(using ReactiveKernels; const gen_offsets = (1, 2, 3)))
        macro_spec = Core.eval(authored, Expr(:macrocall, Symbol("@kernel"),
                                              LineNumberNode(0), definition))
        @test keys(spec) == keys(macro_spec)
        @test Base.invokelatest(prepare(spec; want = :gen_y_7), 2) ==
              Base.invokelatest(prepare(macro_spec; want = :gen_y_7), 2) == 2 + 6 + 7
    end

    @testset "split recipe metadata leaves port names available" begin
        # The split recipe stores its pieces in a named tuple whose fields
        # have the same names as the ports in this generated definition.
        definition = :(model(root::Float64, wholes::Float64, splits::Float64) =
                           sin(root) + cos(wholes) * splits)
        kernel = prepare(ReactiveKernels._kernel_eval_definition(@__MODULE__, definition))
        for (root, wholes, splits) in ((0.3, 0.8, -2.0), (1.0, -0.4, 3.0))
            @test kernel(root, wholes, splits) == sin(root) + cos(wholes) * splits
        end

        fields = :((tag = (saved = 7),))
        @test ReactiveKernels._kernel_construction_locals!(Set{Symbol}(), fields) == Set([:saved])
    end

    @testset "function-shaped definitions, optional types, and exposed ports" begin
        f_calls = Ref(0)
        h_calls = Ref(0)
        f(x, y) = (f_calls[] += 1; x + y)
        h(a) = (h_calls[] += 1; 2a)

        @kernel model(f, h, x, y) = begin
            a = f(x, y)
            out = h(a)
        end

        @test model isa KernelSpec
        @test f_calls[] == 0
        @test h_calls[] == 0
        @test keys(model) == (:f, :h, :x, :y, :a, :out)
        @test inputs(model) == (model.f, model.h, model.x, model.y)
        @test outputs(model) == (model.out,)
        @test all(v -> ReactiveKernels.valtype(v) === Any,
                  (model.f, model.h, model.x, model.y, model.a, model.out))
        @test Tuple(v.name for v in kernel_graph(model).recipes[1].inputs) ==
              (:f, :x, :y)
        @test Tuple(v.name for v in kernel_graph(model).recipes[2].inputs) ==
              (:h, :a)

        kernel = prepare(model)
        @test kernel isa PreparedKernel
        @test @inferred(kernel(f, h, 1.0, 2.0)) == 6.0
        allocated(k, f, h, x, y) = (k(f, h, x, y); @allocated k(f, h, x, y))

        # A short expression body has one public result port named after the
        # kernel. Construction remains declarative: the RHS is not executed
        # until the prepared kernel is called.
        expression_calls = Ref(0)
        counted_increment(x) = (expression_calls[] += 1; x + 1)
        @kernel increment(x) = counted_increment(x)
        @test expression_calls[] == 0
        @test keys(increment) == (:x, :increment)
        @test inputs(increment) == (increment.x,)
        @test outputs(increment) == (increment.increment,)
        @test Tuple(v.name for v in only(kernel_graph(increment).recipes).inputs) == (:x,)
        @test @inferred(prepare(increment)(2)) == 3
        @test expression_calls[] == 1

        @kernel square(x) = x * x
        @test keys(square) == (:x, :square)
        @test Tuple(v.name for v in outputs(square)) == (:square,)
        @test @inferred(prepare(square)(3)) == 9
        @test prepare(square; want = :x)(4) == 4

        @kernel scaled_result(x, scale = 2) = x * scale
        @test @inferred(prepare(scaled_result)(3)) == 6
        @test @inferred(prepare(scaled_result)(3, 4)) == 12

        # A tuple is the value of one result port; it is not confused with a
        # tuple of graph boundary names as explicit `return (a, b)` is.
        @kernel pair_result(x) = (x, x + 1)
        @test Tuple(v.name for v in outputs(pair_result)) == (:pair_result,)
        @test @inferred(prepare(pair_result)(5)) == (5, 6)

        # Bare results are canonical aliases, including typed inputs: no
        # identity recipe and no second physical value are introduced.
        @kernel passthrough(x) = x
        passthrough_graph = kernel_graph(passthrough)
        @test keys(passthrough) == (:x, :passthrough)
        @test isempty(passthrough_graph.recipes)
        @test ReactiveKernels.canon_id(passthrough_graph, passthrough.x.id) ==
              ReactiveKernels.canon_id(passthrough_graph, passthrough.passthrough.id)
        @test @inferred(prepare(passthrough)(11)) == 11

        @kernel typed_passthrough(x::Int) = x
        typed_passthrough_graph = kernel_graph(typed_passthrough)
        @test ReactiveKernels.valtype(typed_passthrough.typed_passthrough) === Int
        @test isempty(typed_passthrough_graph.recipes)
        @test ReactiveKernels.canon_id(typed_passthrough_graph, typed_passthrough.x.id) ==
              ReactiveKernels.canon_id(
                  typed_passthrough_graph, typed_passthrough.typed_passthrough.id,
              )
        @test @inferred(prepare(typed_passthrough)(13)) == 13

        @kernel answer() = 42
        @test inputs(answer) == ()
        @test Tuple(v.name for v in outputs(answer)) == (:answer,)
        @test @inferred(prepare(answer)()) == 42

        # A body on the line after `=` is the same result. Julia 1.14 puts a
        # second line marker before it (refused before 0.2.485).
        @kernel next_line_call(x) =
            x * x
        @test keys(next_line_call) == (:x, :next_line_call)
        @test @inferred(prepare(next_line_call)(3)) == 9
        @kernel next_line_do(xs::Vector{Float64}) =
            map(xs) do x
                y = 2x
                y + 1
            end
        @test Tuple(v.name for v in outputs(next_line_do)) == (:next_line_do,)
        @test @inferred(prepare(next_line_do)([1.0, 2.0])) == [3.0, 5.0]
        @kernel next_line_plate(xs::Vector{Float64}) =
            plate(xs) do x
                2x
            end
        @test Tuple(v.name for v in outputs(next_line_plate)) == (:next_line_plate,)
        @test @inferred(prepare(next_line_plate)([1.0, 2.0])) == [2.0, 4.0]
        @kernel next_line_scan(xs::Vector{Float64}) =
            scan(xs; init = 0.0) do carry, x
                (carry + x, carry + x)
            end
        @test Tuple(v.name for v in outputs(next_line_scan)) == (:next_line_scan,)
        @test @inferred(prepare(next_line_scan)([1.0, 2.0])) == [1.0, 3.0]
        @kernel next_line_name(x::Int) =
            x
        @test isempty(kernel_graph(next_line_name).recipes)
        @test ReactiveKernels.valtype(next_line_name.next_line_name) === Int
        @test @inferred(prepare(next_line_name)(13)) == 13
        @kernel next_line_assignment(x) =
            next_line_out = x + 1
        @test Tuple(v.name for v in outputs(next_line_assignment)) == (:next_line_out,)
        @test @inferred(prepare(next_line_assignment)(2)) == 3
        # A `begin` block of one recipe is a graph and no value, on one line too.
        @kernel block_recipe(x::Float64) = begin
            @recipe (cost = 3) block_out::Float64 = 2x
        end
        @kernel block_recipe_on_a_line(x::Float64) = begin @recipe block_out = 2x end
        for spec in (block_recipe, block_recipe_on_a_line, KernelSpec(:(f(x::Float64) = begin
                @recipe block_out = 2x
            end); mod = @__MODULE__))
            @test Tuple(v.name for v in outputs(spec)) == (:block_out,)
            @test @inferred(prepare(spec)(1.5)) == 3.0
        end
        # A block interpolated into a definition is its value, on the next line too.
        block = Expr(:block, :(y = 2x), :(return y + 1))
        for definition in (:(f(x::Float64) = $block), :(f(x::Float64) =
                $block))
            @test @inferred(prepare(KernelSpec(definition; mod = @__MODULE__))(1.5)) == 4.0
        end

        # Block bodies retain their graph-shaped implicit-sink contract.
        @kernel block_sinks(x) = begin
            left = x + 1
            right = x + 2
        end
        @test Tuple(v.name for v in outputs(block_sinks)) == (:left, :right)
        @test prepare(block_sinks)(1) == (2, 3)

        # Preserve the historical compact one-assignment graph body.
        @kernel compact_assignment(x) = (compact_out = x + 1)
        @test keys(compact_assignment) == (:x, :compact_out)
        @test Tuple(v.name for v in outputs(compact_assignment)) == (:compact_out,)
        @test @inferred(prepare(compact_assignment)(2)) == 3

        # The optional tensorized companion must preserve mutation l-values.
        # Rewriting the indexed target itself into a getindex call makes the
        # generated closure syntactically invalid during package precompile.
        calls = Dict(:out => Ref(0))
        @kernel indexed_counter(x::Float64) = begin
            out::Float64 = (calls[:out][] += 1; x + 1)
        end
        indexed_counter_kernel = prepare(indexed_counter)
        @test indexed_counter_kernel(2.0) == 3.0
        @test calls[:out][] == 1

        # A rewrite that turns indexing into a call (RKPPL's gathers) must
        # resolve `begin`/`end` inside an index against the indexed array
        # first (`_kernel_ref_indices`), as Julia does while lowering `a[...]`.
        as_call(ref) = Expr(:call, :getindex, ref.args[1],
            ReactiveKernels._kernel_ref_indices(ref.args[1], ref.args[2:end])...)
        u = [1.0, 2.0, 3.0]; M = [1.0 2.0; 3.0 4.0; 5.0 6.0]; v = [2, 3]
        for body in (:(u[end:-1:1]), :(u[end]), :(u[begin]), :(u[begin+1:end]),
                     :(M[end, 1]), :(M[1, end]), :(M[end, :]), :(u[v[end]]),
                     :(u[end - v[begin]]))
            @test Base.invokelatest(eval(Expr(:->, :(u, M, v), as_call(body))), u, M, v) ==
                Base.invokelatest(eval(Expr(:->, :(u, M, v), body)), u, M, v)
        end

        @test_throws ArgumentError macroexpand(@__MODULE__, quote
            @kernel same_name(same_name) = same_name
        end)

        @kernel typed_model(f::typeof(f), h::typeof(h),
                            x::Float64, y::Float64) = begin
            a::Float64 = f(x, y)
            out::Float64 = h(a)
        end
        typed_kernel = prepare(typed_model)
        @test @inferred(typed_kernel(f, h, 1.0, 2.0)) == 6.0
        untyped_allocations = allocated(kernel, f, h, 1.0, 2.0)
        typed_allocations = allocated(typed_kernel, f, h, 1.0, 2.0)
        @test untyped_allocations == typed_allocations

        @kernel function mapped(f, x)
            y = f(x)
        end
        @test mapped isa KernelSpec
        @test prepare(mapped)(x -> x + one(x), 2) == 3

        @kernel selected(f, x) = begin
            a = f(x)
            out = 2a
            return a
        end
        @test keys(selected) == (:f, :x, :a, :out)
        @test outputs(selected) == (selected.a,)
        @test prepare(selected)(identity, 3) == 3
        @test prepare(selected; want = :out)(identity, 3) == 6

        # A recipe whose whole RHS is a bare dotted-operator broadcast between
        # two ports (`a .* b`) must lower to a closure, not the bare `.*`
        # symbol as a callee: `.*` is broadcast syntax, not a bound function,
        # so a bare-callee lowering fails at construction with
        # `UndefVarError: .* not defined`.
        @kernel broadcast_mul(a, b) = begin scaled = a .* b end
        @test prepare(broadcast_mul)([1.0, 2.0], 2.0) == [2.0, 4.0]
        @kernel broadcast_add(a, b) = begin summed = a .+ b end
        @test prepare(broadcast_add)([1.0, 2.0], [10.0, 20.0]) == [11.0, 22.0]
        # A genuine bound infix operator between two ports (`+`) still takes the
        # bare-callee hot path unchanged.
        @kernel bound_add(a, b) = begin summed = a + b end
        @test prepare(bound_add)(1.0, 2.0) == 3.0

        @test_throws ArgumentError macroexpand(@__MODULE__, quote
            @kernel repeated(x, x) = begin
                y = x + 1
            end
        end)

        default_calls = Ref(0)
        @kernel configurable(x, scale = begin
                                 default_calls[] += 1
                                 2
                             end;
                             offset = scale + 1,
                             transform = identity,
                             required) = begin
            out = transform(x * scale + offset + required)
        end

        @test default_calls[] == 0
        @test keys(configurable) ==
              (:x, :scale, :offset, :transform, :required, :out)
        @test Tuple(value.name for value in inputs(configurable)) ==
              (:x, :scale, :offset, :transform, :required)
        configurable_kernel = prepare(configurable)
        @test inputs(configurable_kernel) == inputs(configurable)
        @test outputs(configurable_kernel) == outputs(configurable)
        @test code_expr(configurable_kernel) == code_expr(plan(configurable))
        @test @inferred(configurable_kernel(3; required = 4)) == 13
        @test default_calls[] == 1
        @test @inferred(configurable_kernel(3, 5; required = 4)) == 25
        @test default_calls[] == 1
        @test @inferred(configurable_kernel(
            3; offset = 10, transform = x -> 2x, required = 4,
        )) == 40
        @test default_calls[] == 2
        configurable_allocations(kernel) = begin
            kernel(3; required = 4)
            @allocated kernel(3; required = 4)
        end
        @test configurable_allocations(configurable_kernel) == 0
        @test_throws UndefKeywordError configurable_kernel(3)
        @test_throws ArgumentError configurable_kernel(3; required = 4, extra = 1)
        @test_throws MethodError configurable_kernel()
        @test_throws MethodError configurable_kernel(1, 2, 3)

        @kernel function long_defaults(x = 2; offset = x + 1)
            out = x + offset
        end
        @test @inferred(prepare(long_defaults)()) == 5
        @test @inferred(prepare(long_defaults)(4; offset = 10)) == 14

        @kernel keyword_chain(x; first = x + 1, second = first + 1) = begin
            out = x + first + second
        end
        @test @inferred(prepare(keyword_chain)(1)) == 6
        @test @inferred(prepare(keyword_chain)(1; first = 10)) == 22

        @kernel keyword_only(; x = 1, y = x + 1) = begin
            out = x + y
        end
        @test @inferred(prepare(keyword_only)()) == 3
        @test @inferred(prepare(keyword_only)(y = 10)) == 11

        @kernel configurable_diagnostic(out) = begin
            doubled = 2out
        end
        configurable_extended = merge(configurable, configurable_diagnostic)
        @test @inferred(prepare(configurable_extended)(3; required = 4)) == 13

        cache = PreparationCache()
        cached_configurable = prepare!(cache, configurable)
        @test @inferred(cached_configurable(3; required = 4)) == 13

        @test_throws ArgumentError macroexpand(@__MODULE__, quote
            @kernel invalid_optional(x = 1, y) = begin
                out = x + y
            end
        end)
        @test_throws ArgumentError macroexpand(@__MODULE__, quote
            @kernel invalid_vararg(x, rest...) = begin
                out = x
            end
        end)
        @test_throws ArgumentError macroexpand(@__MODULE__, quote
            @kernel invalid_keyword_splat(x; kwargs...) = begin
                out = x
            end
        end)
    end

    @testset "direct stateless KernelSpec calls inline one fused graph" begin
        @kernel nested_piece(x::Float64) = begin
            shifted::Float64 = x + 1
            squared::Float64 = abs2(shifted)
            return (shifted, squared)
        end

        @kernel nested_model(left::Float64, right::Float64) = begin
            (left_shifted::Float64, left_squared::Float64) = nested_piece(left)
            (right_shifted::Float64, right_squared::Float64) = nested_piece(right)
            total::Float64 = left_squared + right_squared
            return (left_shifted, right_shifted, total)
        end

        @test length(kernel_graph(nested_model).recipes) == 5
        left_plan = plan(nested_model; want = :left_shifted)
        total_plan = plan(nested_model; want = :total)
        @test length(left_plan.recipes) == 1
        @test length(total_plan.recipes) == 5
        @test @inferred(prepare(left_plan)(2.0, 4.0)) == 3.0
        @test @inferred(prepare(total_plan)(2.0, 4.0)) == 34.0
        @test !occursin("nested_piece", sprint(show, code_expr(total_plan)))
        @test ReactiveState(nested_model; materialize = :total).graph ===
              kernel_graph(nested_model)
        @test visualize(total_plan).subject === total_plan

        @kernel qualified_model(x::Float64) = begin
            y::Float64 = AuthoringNestedKernelFixture.qualified_piece(x)
            return y
        end
        @test @inferred(prepare(qualified_model)(2.0)) == 3.0

        @kernel repeated_argument_model(x::Float64) = begin
            y::Float64 = AuthoringNestedKernelFixture.qualified_sum(x, x)
            return y
        end
        @test @inferred(prepare(repeated_argument_model)(2.0)) == 4.0
        @kernel nested_expression_argument(x::Float64) = begin
            y::Float64 =
                AuthoringNestedKernelFixture.qualified_sum(x, x + 1)
            return y
        end
        @test prepare(nested_expression_argument)(2.0) == 5.0
        @test !occursin("qualified_sum(",
            sprint(show, code_expr(prepare(nested_expression_argument))))

        @kernel nested_cse_piece(x::Float64) = begin
            @recipe (cse_key = :nested_increment) y::Float64 = x + 1
            return y
        end
        @kernel nested_cse_model(x::Float64) = begin
            first::Float64 = nested_cse_piece(x)
            second::Float64 = nested_cse_piece(x)
            return (first, second)
        end
        @test length(kernel_graph(nested_cse_model).recipes) == 1
        @test @inferred(prepare(nested_cse_model)(2.0)) == (3.0, 3.0)

        # Plain operations (no explicit cse_key) merge across repeated
        # splices too (planner-branch-a-380e2405): without this, N repeated
        # calls manufacture N alternative producers and the exact planner
        # search goes exponential in N.
        @kernel nested_plain_piece(x::Float64) = begin
            y::Float64 = exp(x)
            return y
        end
        @kernel nested_plain_twice(u::Float64) = begin
            a::Float64 = nested_plain_piece(u)
            b::Float64 = nested_plain_piece(u)
            s::Float64 = a + b
            return s
        end
        plain_graph = kernel_graph(nested_plain_twice)
        # Native lowering can wrap exp; the shared value still has one producer.
        @test length(ReactiveKernels.producers_of(
            plain_graph, nested_plain_twice[:a].id,
        )) == 1
        @test ReactiveKernels.canon_id(plain_graph, nested_plain_twice[:a].id) ==
              ReactiveKernels.canon_id(plain_graph, nested_plain_twice[:b].id)
        @test @inferred(prepare(plan(nested_plain_twice; want = :s))(1.0)) ==
              2 * exp(1.0)

        @kernel nested_identity(x::Int) = begin
            y::Int = x
            return y
        end
        @kernel identity_model(x::Int) = begin
            y::Int = nested_identity(x)
            return y
        end
        identity_graph = kernel_graph(identity_model)
        @test isempty(identity_graph.recipes)
        @test ReactiveKernels.canon_id(identity_graph, identity_model.x.id) ==
              ReactiveKernels.canon_id(identity_graph, identity_model.y.id)
        @test @inferred(prepare(identity_model)(3)) == 3

        @kernel nested_bad_input(x::Int) = begin
            (shifted::Float64, squared::Float64) = nested_piece(x)
            return shifted
        end
        @test_throws MethodError prepare(nested_bad_input)(2)
        @kernel nested_bad_output(x::Float64) = begin
            (shifted::Int, squared::Float64) = nested_piece(x)
            return shifted
        end
        @test prepare(nested_bad_output)(2.0) === 3
        @test_throws InexactError prepare(nested_bad_output)(2.5)
        # A multi-output call bound to one name is a record of the results: the
        # child is spliced and its outputs packed. A declared tuple stays one.
        # (`nested_piece` is a testset local, so the splice happens when the
        # recipe is added rather than while the macro expands.)
        @kernel nested_tuple_value(x::Float64) = begin
            packed = nested_piece(x)
            return packed
        end
        @test @inferred(prepare(nested_tuple_value)(2.0)) === (shifted = 3.0, squared = 9.0)
        @test !occursin("nested_piece",
                        sprint(show, code_expr(plan(nested_tuple_value))))
        @kernel nested_tuple_typed(x::Float64) = begin
            packed::Tuple{Float64,Float64} = nested_piece(x)
            return packed
        end
        @test @inferred(prepare(nested_tuple_typed)(2.0)) === (3.0, 9.0)
        @kernel nested_tuple_read(x::Float64) = begin
            packed = nested_piece(x)
            total::Float64 = packed[1] + packed[2]
            return total
        end
        @test @inferred(prepare(nested_tuple_read)(2.0)) == 12.0
        produces(p, name) = any(r -> any(o -> o.name === name, r.outputs), p.recipes)

        # A module binding resolves while the macro expands: the one-name port
        # takes the type of the child's record, and a strict subexpression
        # lifts the call to its record. The pack reads every output, so the whole
        # child boundary is computed though one element is used.
        @kernel qualified_tuple_value(x::Float64) = begin
            packed = AuthoringNestedKernelFixture.qualified_pair(x)
            return packed
        end
        @test ReactiveKernels.valtype(qualified_tuple_value[:packed]) ==
              @NamedTuple{shifted::Float64, squared::Float64}
        @test @inferred(prepare(qualified_tuple_value)(2.0)) === (shifted = 3.0, squared = 9.0)
        @kernel qualified_tuple_projection(x::Float64) = begin
            lead::Float64 = AuthoringNestedKernelFixture.qualified_pair(x)[1] + 1
            return lead
        end
        projection_plan = plan(qualified_tuple_projection; want = :lead)
        @test @inferred(prepare(projection_plan)(2.0)) == 4.0
        @test produces(projection_plan, :squared)
        # No runtime call remains; the lifted value is named for the call.
        projection_code = sprint(show, code_expr(projection_plan))
        @test !occursin("qualified_pair(", projection_code)
        @test occursin("var\"lead.qualified_pair\" =", projection_code)
        @kernel qualified_tuple_cells(xs) = begin
            ys = plate(xs) do x
                AuthoringNestedKernelFixture.qualified_pair(x)[1] *
                    AuthoringNestedKernelFixture.qualified_pair(x)[2]
            end
            return ys
        end
        @test prepare(qualified_tuple_cells)([1.0, 2.0]) == [8.0, 27.0]

        # Julia's `(a,) = t` binds the leading element; the unnamed trailing
        # output stays prunable.
        @kernel nested_partial(x::Float64) = begin
            (shifted::Float64,) = nested_piece(x)
            return shifted
        end
        partial_plan = plan(nested_partial; want = :shifted)
        @test @inferred(prepare(partial_plan)(2.0)) == 3.0
        @test !produces(partial_plan, :squared)
        @kernel nested_partial_untyped(x::Float64) = begin
            (lead,) = nested_piece(x)
            return lead
        end
        @test @inferred(prepare(nested_partial_untyped)(2.0)) == 3.0
        # A single-output child returns its one value, so `(a,) = child(x)`
        # binds that value's first element.
        @kernel nested_pair_value(x::Float64) = begin
            pair = (x + 1, x * x)
            return pair
        end
        @kernel nested_single_partial(x::Float64) = begin
            (lead,) = nested_pair_value(x)
            return lead
        end
        @test @inferred(prepare(nested_single_partial)(2.0)) == 3.0

        # refused: a Float64 port cannot hold the two-output tuple; Julia's
        # `s::Float64 = (3.0, 9.0)` fails the same conversion.
        @test_throws ArgumentError begin
            @kernel nested_scalar_target(x::Float64) = begin
                shifted::Float64 = nested_piece(x)
                return shifted
            end
        end
        # refused: more names than outputs; Julia's destructuring throws a
        # BoundsError for `(a, b, c) = (3.0, 9.0)`.
        @test_throws ArgumentError begin
            @kernel nested_long_destructure(x::Float64) = begin
                (a::Float64, b::Float64, c::Float64) = nested_piece(x)
                return a
            end
        end

        @test_throws ArgumentError begin
            @kernel nested_bad_metadata(x::Float64) = begin
                @recipe (cost = 2) (shifted::Float64, squared::Float64) =
                    nested_piece(x)
                return shifted
            end
        end

        @kernel nested_default(x::Float64 = 1.0) = begin
            y::Float64 = x + 1
            return y
        end
        @kernel nested_explicit_default(x::Float64) = begin
            y::Float64 = nested_default(x)
            return y
        end
        @test @inferred(prepare(nested_explicit_default)(2.0)) == 3.0
        # An omitted default is the child's own, as in Julia.
        @kernel nested_omitted_default() = begin
            y::Float64 = nested_default()
            return y
        end
        @test @inferred(prepare(nested_omitted_default)()) == 2.0
    end

    @testset "a one-name tuple left side binds the first element" begin
        # Julia lowers `(a,) = value` to `getfield(Base.indexed_iterate(value, 1), 1)`.
        pair_of(x) = (x, 2x)
        @kernel short_port(x::Float64) = begin
            t = (x, 2x)
            (a,) = t
            return a
        end
        @test @inferred(prepare(short_port)(2.0)) == 2.0
        # The element read is its own recipe, never an alias of the whole `t`.
        short_graph = kernel_graph(short_port)
        @test ReactiveKernels.canon_id(short_graph, short_port[:a].id) !=
              ReactiveKernels.canon_id(short_graph, short_port[:t].id)
        @test occursin("a = _kernel_destructure_first(t)", explain(plan(short_port)))

        @kernel short_literal(x::Float64) = begin
            (a,) = (x, 2x)
            return a
        end
        @test @inferred(prepare(short_literal)(2.0)) == 2.0
        @kernel short_call(x::Float64) = begin
            (a::Float64,) = pair_of(x)
            b = a + 1
            return b
        end
        @test @inferred(prepare(short_call)(2.0)) == 3.0
        @kernel short_trailing_comma(x::Float64) = begin
            a, = pair_of(x)
            return a
        end
        @test @inferred(prepare(short_trailing_comma)(2.0)) == 2.0
        @kernel short_containers(x::Float64) = begin
            (v,) = [x, 2x]
            (n,) = (p = 3x, q = 4x)
            (s,) = x
            total = v + n + s
            return total
        end
        @test @inferred(prepare(short_containers)(2.0)) == 2.0 + 6.0 + 2.0
        # Several names keep the multi-output recipe's own destructuring.
        @kernel short_mixed(x::Float64) = begin
            t = (x, 2x, 3x)
            (a,) = t
            (b, c) = t
            total = a + b + c
            return total
        end
        @test @inferred(prepare(short_mixed)(2.0)) == 2.0 + 2.0 + 4.0
        @kernel short_in_cell(xs) = begin
            ys = plate(xs) do x
                (a,) = (x, 2x)
                a + 1
            end
            return ys
        end
        @test prepare(short_in_cell)([1.0, 2.0]) == [2.0, 3.0]
        # A destructured plate binds its first cell, not the array.
        @kernel short_plate(xs) = begin
            (lead,) = plate(xs) do x
                2x
            end
            return lead
        end
        @test prepare(short_plate)([1.0, 2.0]) == 2.0
    end

    @testset "typed ports, zero-execution construction, and metadata" begin
        calls = Ref(0)
        pair(x) = (calls[] += 1; (x + 1, x + 2))
        direct(x) = (calls[] += 1; x)
        finish(a, b) = (calls[] += 1; a + b)

        spec = @kernel begin
            x::Float64
            @recipe (cost = 1.2, cse_key = :pair) (a::Float64, b::Float64) = pair(x)
            @recipe (cost = 1.0) a = direct(x)
            out::Float64 = finish(a, b)
            return out
        end

        @test calls[] == 0
        @test spec isa KernelSpec
        @test keys(spec) == (:x, :a, :b, :out)
        @test hasproperty(spec, :graph)
        @test hasproperty(spec, :x)
        @test inputs(spec) == (spec[:x],)
        @test outputs(spec) == (spec[:out],)
        @test ReactiveKernels.valtype(spec[:x]) === Float64
        @test kernel_graph(spec).recipes[1].cost == 1.2
        @test kernel_graph(spec).recipes[1].cse_key === :pair
        @test kernel_graph(spec).recipes[1].op === pair
        @test length(kernel_graph(spec).recipes[1].outputs) == 2
        @test length(kernel_graph(spec).producers[spec[:a].id]) == 2

        planned = plan(spec)
        @test [r.id for r in planned.recipes] == [1, 3]
        @test prepare(spec)(2.0) == 7.0
        @test calls[] == 2
        @test ReactiveState(spec; materialize = :a).graph === kernel_graph(spec)
        @test visualize(spec).subject === kernel_graph(spec)
        @test occursin("digraph ReactiveKernels", dot_source(spec))

        only_a = prepare(spec; want = :a)
        @test only_a(9.0) == 9.0
        @test inputs(only_a) == (spec[:x],)
        @test outputs(only_a) == (spec[:a],)

        explicit_values = prepare(spec; have = spec.x, want = spec.out)
        @test explicit_values(2.0) == 7.0
        forged_have_name = Value{Float64}(spec.x.id, :forged)
        forged_have_type = Value{Int}(spec.x.id, spec.x.name)
        forged_want_name = Value{Float64}(spec.out.id, :forged)
        forged_want_type = Value{Int}(spec.out.id, spec.out.name)
        @test_throws ArgumentError prepare(
            spec; have = forged_have_name, want = spec.out,
        )
        @test_throws ArgumentError prepare(
            spec; have = forged_have_type, want = spec.out,
        )
        @test_throws ArgumentError prepare(
            spec; have = spec.x, want = forged_want_name,
        )
        @test_throws ArgumentError prepare(
            spec; have = spec.x, want = forged_want_type,
        )

        computed_calls = Ref(0)
        makeop() = (computed_calls[] += 1; identity)
        computed_callee = @kernel begin
            x::Int
            y::Int = makeop()(x)
            return y
        end
        @test computed_calls[] == 0
        computed_kernel = prepare(computed_callee)
        @test computed_calls[] == 0
        @test computed_kernel(3) == 3
        @test computed_calls[] == 1

        property_calls = Ref(0)
        callable_source = AuthoringComputedCalleeFixture.CallableSource(property_calls)
        property_callee = @kernel begin
            x::Int
            y::Int = callable_source.op(x)
            return y
        end
        @test property_calls[] == 0
        property_kernel = prepare(property_callee)
        @test property_calls[] == 0
        @test property_kernel(4) == 4
        @test property_calls[] == 1
    end

    @testset "caller scope and dependency hygiene" begin
        scoped = AuthoringScopeFixture.make_spec(3.0)
        first_recipe = kernel_graph(scoped).recipes[1]
        @test Tuple(v.name for v in first_recipe.inputs) == (:x,)
        @test Tuple(v.name for v in kernel_graph(scoped).recipes[2].inputs) == (:y,)
        @test Tuple(v.name for v in kernel_graph(scoped).recipes[3].inputs) == (:tagged,)
        @test Tuple(v.name for v in kernel_graph(scoped).recipes[4].inputs) == (:tagged,)
        @test prepare(scoped)(2.0, 10.0, 20.0, 30.0) == (17.0, 17.0)

        reserved = @kernel begin
            __callables__::Int
            x::Int
            __caches__::Int = __callables__ + x
            return __caches__
        end
        @test prepare(reserved)(2, 3) == 5

        field_collision = @kernel begin
            graph::Int
            out::Int = graph + 1
            return out
        end
        @test field_collision.graph === kernel_graph(field_collision)
        @test field_collision[:graph] isa Value{Int}
        @test :graph in propertynames(field_collision)
        @test count(name -> name === :graph, propertynames(field_collision)) == 1
        @test prepare(field_collision)(2) == 3

        storage_collision = @kernel begin
            ports::Int
            port_order::Int
            have_names::Int
            want_names::Int
            call_signature::Int
            out::Int = ports + port_order + have_names + want_names + call_signature
            return out
        end
        @test storage_collision.ports isa Dict
        @test storage_collision.port_order isa Vector{Symbol}
        @test storage_collision.have_names isa Vector{Symbol}
        @test storage_collision.want_names isa Vector{Symbol}
        @test storage_collision.call_signature === nothing
        for name in (:ports, :port_order, :have_names, :want_names, :call_signature)
            @test storage_collision[name] isa Value{Int}
            @test name in propertynames(storage_collision)
            @test count(==(name), propertynames(storage_collision)) == 1
        end
        @test prepare(storage_collision)(1, 2, 3, 4, 5) == 15

        @test prepare(AuthoringNameCollisionFixture.make_module_spec())(2) == 3
        @test prepare(AuthoringNameCollisionFixture.make_local_spec(1, 2))(2) == 4

        # A kernel body reads as Julia reads a function body: a statement
        # reads only names defined above it (decision 1c6l3c5, "Require
        # definition before use"), and a plain assignment never rebinds a
        # name, since a second producer would be an alternative the planner
        # may not select; that is declared with `@recipe` (sweep todo
        # 2026-12-11T14-19-29-604-1ei0upo, decision 0qvzfus).
        expansion_error(ex) = try
            macroexpand(@__MODULE__, ex)
            nothing
        catch err
            err isa LoadError ? err.error : err
        end
        refused(ex, words...) = (err = expansion_error(ex);
            err isa ArgumentError && all(w -> occursin(w, err.msg), words))

        @test refused(quote
            @kernel begin
                y::Int = x + 1
                x::Int
                return y
            end
        end, "`y::Int = x + 1` reads `x`, which a later statement defines", "move the definition")
        # A macro call is quoted without the place it was written at.
        @test refused(quote
            @kernel begin
                y = @. exp(x) + 1
                x::Vector{Float64}
                return y
            end
        end, "@kernel: `y = @__dot__(exp(x) + 1)` reads `x`")
        @test refused(quote
            @kernel begin
                z::Int = y + 1
                y::Int = x + 1
                x::Int
                return z
            end
        end, "reads `y`, which a later statement defines")
        @test refused(quote
            @kernel begin
                @recipe (cost = 0) y = x + 1
                x::Int
                return y
            end
        end, "reads `x`")
        @test refused(quote
            @kernel f(x::Int) = begin
                y::Int = x + 1
                y::Int = y + 1
                return y
            end
        end, "`y` is assigned twice", "@recipe")
        @test refused(quote
            @kernel f(x::Int) = begin
                x::Int = 2
                return x
            end
        end, "`x` is an argument and is assigned in the body", "@recipe")

        # The same rules hold in a body inside a statement: a plate cell, a
        # scan step, an `@plate for` body and an endpoint method, where the
        # second assignment previously replaced nothing (a cell
        # `t = 2vi; t = t + 1; t` returned `2vi`).
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = plate(v) do vi
                    t = 2vi
                    t = t + 1
                    t
                end
                return y
            end
        end, "in a plate cell, `t` is assigned twice")
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = plate(v) do vi
                    vi = 2vi
                    vi
                end
                return y
            end
        end, "in a plate cell, `vi` is an argument of the body")
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = plate(v) do vi
                    s = t + 1
                    t = 2vi
                    s
                end
                return y
            end
        end, "in a plate cell", "reads `t`, which a later statement defines")
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = scan(v; init = 0.0) do acc, vi
                    t = acc + vi
                    t = 2t
                    (t, t)
                end
                return y
            end
        end, "in a scan step, `t` is assigned twice")
        @test refused(quote
            @kernel f(y::Vector{Float64}, s::Float64) = begin
                @plate for i in eachindex(y)
                    t = y[i]
                    t = t / s
                    z[i] = t
                end
                return z
            end
        end, "in an `@plate for` body, `t` is assigned twice")
        @test refused(quote
            @kernel f(x::Float64) = begin
                g(y::Float64)::Float64 = begin
                    t::Float64 = 2y
                    t::Float64 = t + x
                    return t
                end
            end
        end, "in endpoint `g`, `t` is assigned twice")

        cell_in_order = @kernel begin
            v::Vector{Float64}
            y = plate(v) do vi
                t = 2vi
                u = t + 1
                u
            end
            return y
        end
        @test prepare(cell_in_order)([0.5, 1.5]) == [2.0, 4.0]

        in_order = @kernel begin
            x::Int
            y::Int = x + 1
            z::Int = y + 1
            return z
        end
        @test Tuple(v.name for v in kernel_graph(in_order).recipes[2].inputs) == (:y,)
        @test prepare(in_order)(2) == 4

        declared_alternative = @kernel begin
            x::Int
            @recipe (cost = 0) y = x + 1
            @recipe (cost = 2) y::Int = x + 2
            return y
        end
        @test length(ReactiveKernels.producers_of(
            kernel_graph(declared_alternative), declared_alternative.y.id,
        )) == 2
        @test prepare(declared_alternative)(2) == 3

        # `@recipe` with no options declares the alternative alone, and an
        # argument's alternative producer reads names defined above it.
        @kernel linked(scale::Float64) = begin
            log_scale::Float64 = log(scale)
            @recipe scale::Float64 = exp(log_scale)
            return log_scale
        end
        @test length(ReactiveKernels.producers_of(kernel_graph(linked), linked.scale.id)) == 1
        @test prepare(linked)(2.0) == log(2.0)

        qualified = AuthoringForwardFixture.qualified_global()
        @test isempty(only(kernel_graph(qualified).recipes).inputs)
        @test prepare(qualified)(2) == 42

        shadowed = @kernel begin
            source::Int
            @recipe (effectful = true) a::Int = source + 100
            sequential::Int = begin
                a = 4
                a + 1
            end
            branched::Int = begin
                if source > 0
                    a = 6
                else
                    a = 7
                end
                a
            end
            local_function::Int = begin
                a(x) = x + 8
                a(1)
            end
            declared::Int = begin
                local a = 10
                a + 1
            end
            return (sequential, branched, local_function, declared)
        end
        shadow_recipes = kernel_graph(shadowed).recipes[2:end]
        @test isempty(shadow_recipes[1].inputs)
        @test Tuple(v.name for v in shadow_recipes[2].inputs) == (:source,)
        @test isempty(shadow_recipes[3].inputs)
        @test isempty(shadow_recipes[4].inputs)
        @test prepare(shadowed)(1) == (5, 6, 9, 11)

        long_form_function = @kernel begin
            source::Int
            @recipe (effectful = true) a::Int = source + 100
            result::Int = begin
                function a(x)
                    x + 8
                end
                a(1)
            end
            return result
        end
        @test isempty(kernel_graph(long_form_function).recipes[2].inputs)
        @test prepare(long_form_function)(1) == 9

        # A parameter is a name of the function's body only: the statement
        # around it still reads the input that has the same name.
        inputs(k) = Tuple(v.name for v in only(kernel_graph(k).recipes).inputs)
        same_name = (
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(c) = c + 1.0
                    g(c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    function g(c)
                        c + 1.0
                    end
                    g(c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(c::T) where {T} = c + one(T)
                    g(c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(; c = 5.0) = c + 1.0
                    g(; c = c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(c...) = sum(c)
                    g(c, 1.0)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g = function (c)
                        c + 1.0
                    end
                    g(c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(c)::Float64 = c + 1.0
                    g(c)
                end
                return y
            end),
            (@kernel begin
                c::Float64
                y::Float64 = begin
                    g(c) = c
                    total = 1.0
                    for _ in 1:2
                        total += g(c) / 2
                    end
                    total
                end
                return y
            end),
        )
        for k in same_name
            @test inputs(k) == (:c,)
            @test prepare(k)(1.0) == 2.0
            @test prepare(k)(3.0) == 4.0
        end

        # The body of `g(…)::T = …` is a function body too. Its parameter was
        # read as the input or, here, as the statement's own result.
        annotated = @kernel begin
            c::Float64
            y::Float64 = begin
                g(y)::Float64 = y + 1.0
                g(c)
            end
            return y
        end
        @test inputs(annotated) == (:c,)
        @test prepare(annotated)(1.0) == 2.0

        # Julia evaluates a return type in the body, so it may be an input.
        for k in ((@kernel begin
                      T::DataType
                      c::Float64
                      y = begin
                          g(c)::T = c + 1
                          g(c)
                      end
                      return y
                  end),
                  (@kernel begin
                      T::DataType
                      c::Float64
                      y = begin
                          function g(c)::T
                              c + 1
                          end
                          g(c)
                      end
                      return y
                  end))
            @test Set(inputs(k)) == Set((:T, :c))
            @test prepare(k)(Float32, 1.0) === 2.0f0
        end

        short_default_capture = @kernel begin
            a::Int
            y::Int = begin
                f(; x = a) = x + 1
                f()
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(short_default_capture).recipes,
        ).inputs) == (:a,)
        @test prepare(short_default_capture)(2) == 3

        long_default_capture = @kernel begin
            a::Int
            y::Int = begin
                function f(x = a)
                    x + 2
                end
                f()
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(long_default_capture).recipes,
        ).inputs) == (:a,)
        @test prepare(long_default_capture)(2) == 4

        shadowed_default = @kernel begin
            source::Int
            @recipe (effectful = true) a::Int = source + 100
            y::Int = begin
                f(; x = begin
                    a = 4
                    a
                end) = x + 1
                f()
            end
            return y
        end
        @test isempty(kernel_graph(shadowed_default).recipes[2].inputs)
        @test prepare(shadowed_default)(1) == 5

        earlier_parameter_default = @kernel begin
            source::Int
            @recipe (effectful = true) x::Int = source + 100
            y::Int = begin
                f(x, y = x) = y
                f(4)
            end
            return y
        end
        @test isempty(kernel_graph(earlier_parameter_default).recipes[2].inputs)
        @test prepare(earlier_parameter_default)(1) == 4

        for_scope = @kernel begin
            i::Int
            y::Int = begin
                before = i
                for i in 1:2
                    nothing
                end
                before + i
            end
            return y
        end
        @test Tuple(v.name for v in only(kernel_graph(for_scope).recipes).inputs) == (:i,)
        @test prepare(for_scope)(10) == 20

        generator_scope = @kernel begin
            i::Int
            y::Int = sum(i for i in 1:2) + i
            return y
        end
        @test Tuple(v.name for v in only(kernel_graph(generator_scope).recipes).inputs) ==
              (:i,)
        @test prepare(generator_scope)(10) == 13

        filtered_generator = @kernel begin
            source::Int
            xs::Vector{Int}
            @recipe (effectful = true) x::Int = source + 100
            y::Vector{Int} = [x for x in xs if isodd(x)]
            return y
        end
        @test Tuple(v.name for v in kernel_graph(filtered_generator).recipes[2].inputs) ==
              (:xs,)
        @test prepare(filtered_generator)(1, [1, 2, 3]) == [1, 3]

        filtered_noncollision = @kernel begin
            xs::Vector{Int}
            threshold::Int
            y::Vector{Int} = [x for x in xs if x > threshold]
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(filtered_noncollision).recipes,
        ).inputs) == Set((:xs, :threshold))
        @test prepare(filtered_noncollision)([1, 2, 3], 1) == [2, 3]

        comma_outer_scope = @kernel begin
            x::Int
            xs::Vector{Int}
            y::Matrix{Int} = [x + y for x in xs, y in 1:x]
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(comma_outer_scope).recipes,
        ).inputs) == Set((:x, :xs))
        @test prepare(comma_outer_scope)(3, [2, 3]) == [3 4 5; 4 5 6]

        comma_filtered_noncollision = @kernel begin
            xs::Vector{Int}
            ys::Vector{Int}
            threshold::Int
            z::Vector{Int} = [
                x + y for x in xs, y in ys if x + y > threshold
            ]
            return z
        end
        @test Set(v.name for v in only(
            kernel_graph(comma_filtered_noncollision).recipes,
        ).inputs) == Set((:xs, :ys, :threshold))
        @test prepare(comma_filtered_noncollision)([1, 2], [2, 3], 3) == [4, 4, 5]

        comma_three_iterators = @kernel begin
            x::Int
            y::Int
            xs::Vector{Int}
            z::Vector{Int} = [
                x + y + z for x in xs, y in 1:x, z in 1:y if z < x
            ]
            return z
        end
        @test Set(v.name for v in only(
            kernel_graph(comma_three_iterators).recipes,
        ).inputs) == Set((:x, :y, :xs))
        @test prepare(comma_three_iterators)(3, 2, [2, 3]) ==
              [4, 5, 5, 6, 6, 7, 6, 7, 8]

        nested_filtered_generator = @kernel begin
            source::Int
            xs::Vector{Int}
            @recipe (effectful = true) x::Int = source + 100
            @recipe (effectful = true) y::Int = source + 200
            z::Vector{Int} = [
                x + y for x in xs if x > 0 for y in 1:x if y < x
            ]
            return z
        end
        @test Tuple(
            v.name for v in kernel_graph(nested_filtered_generator).recipes[3].inputs
        ) == (:xs,)
        @test prepare(nested_filtered_generator)(1, [2, 3]) == [3, 4, 5]

        while_scope = @kernel begin
            a::Int
            y::Int = begin
                before = a
                while false
                    a = 1
                end
                before + a
            end
            return y
        end
        @test Tuple(v.name for v in only(kernel_graph(while_scope).recipes).inputs) ==
              (:a,)
        @test prepare(while_scope)(10) == 20

        catch_only = @kernel begin
            source::Int
            @recipe (effectful = true) a::Int = source + 100
            caught::Int = try
                error("expected")
            catch a
                5
            end
            return caught
        end
        @test isempty(kernel_graph(catch_only).recipes[2].inputs)
        @test prepare(catch_only)(1) == 5

        catch_outer = @kernel begin
            a::Int
            y::Int = begin
                caught = try
                    error("expected")
                catch a
                    5
                end
                caught + a
            end
            return y
        end
        @test Tuple(v.name for v in only(kernel_graph(catch_outer).recipes).inputs) ==
              (:a,)
        @test prepare(catch_outer)(10) == 15

        no_read_assignment = @kernel begin
            source::Int
            @recipe (effectful = true) a::Int = source + 100
            y::Int = begin
                a = 4
                5
            end
            return y
        end
        @test isempty(kernel_graph(no_read_assignment).recipes[2].inputs)
        @test prepare(no_read_assignment)(1) == 5

        read_modify_assignment = @kernel begin
            a::Int
            y::Int = begin
                a = a + 1
                a
            end
            return y
        end
        @test Tuple(
            v.name for v in only(kernel_graph(read_modify_assignment).recipes).inputs
        ) == (:a,)
        @test prepare(read_modify_assignment)(10) == 11

        indexed_assignment = @kernel begin
            a::Vector{Int}
            i::Int
            y::Int = begin
                b = copy(a)
                b[i] = 9
                sum(b)
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(indexed_assignment).recipes,
        ).inputs) == (:a, :i)
        @test prepare(indexed_assignment)([1, 2], 2) == 10

        rhs_before_target = @kernel begin
            source::Int
            a::Vector{Int}
            @recipe (effectful = true) i::Int = source + 100
            y::Vector{Int} = begin
                b = copy(a)
                b[i] = (i = 1; 9)
                b
            end
            return y
        end
        @test Tuple(v.name for v in kernel_graph(rhs_before_target).recipes[2].inputs) ==
              (:a,)
        @test prepare(rhs_before_target)(1, [2, 3]) == [9, 3]

        rhs_before_typed_target = @kernel begin
            @recipe (effectful = true) T::DataType = Int
            y::Int = begin
                x::T = (T = Int; 2)
                x
            end
            return y
        end
        @test isempty(kernel_graph(rhs_before_typed_target).recipes[2].inputs)
        @test prepare(rhs_before_typed_target; have = ())() == 2

        typed_let = @kernel begin
            T::DataType
            y::Int = let x::T = 2
                x
            end
            return y
        end
        @test Tuple(v.name for v in only(kernel_graph(typed_let).recipes).inputs) ==
              (:T,)
        @test prepare(typed_let)(Int) == 2

        declared_typed_let = @kernel begin
            T::DataType
            y::Int = let x::T
                x = 2
                x
            end
            return y
        end
        @test Tuple(
            v.name for v in only(kernel_graph(declared_typed_let).recipes).inputs
        ) == (:T,)
        @test prepare(declared_typed_let)(Int) == 2

        typed_for = @kernel begin
            T::DataType
            xs::Vector{Int}
            y::Int = begin
                total = 0
                for x::T in xs
                    total += x
                end
                total
            end
            return y
        end
        @test Set(v.name for v in only(kernel_graph(typed_for).recipes).inputs) ==
              Set((:T, :xs))
        @test prepare(typed_for)(Int, [1, 2]) == 3

        typed_comprehension = @kernel begin
            T::DataType
            xs::Vector{Int}
            y::Vector{Int} = [x for x::T in xs]
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(typed_comprehension).recipes,
        ).inputs) == Set((:T, :xs))
        @test prepare(typed_comprehension)(Int, [1, 2]) == [1, 2]

        filtered_typed_comprehension = @kernel begin
            T::DataType
            xs::Vector{Int}
            y::Vector{Int} = [x for x::T in xs if isodd(x)]
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(filtered_typed_comprehension).recipes,
        ).inputs) == Set((:T, :xs))
        @test prepare(filtered_typed_comprehension)(Int, [1, 2, 3]) == [1, 3]

        target_receivers = @kernel begin
            a::Vector{Int}
            box::AuthoringComputedCalleeFixture.Box
            y::Int = begin
                copy(a)[1] = 9
                deepcopy(box).value = 8
                17
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(target_receivers).recipes,
        ).inputs) == (:a, :box)
        @test prepare(target_receivers)(
            [1, 2], AuthoringComputedCalleeFixture.Box(1),
        ) == 17

        property_assignment = @kernel begin
            box::AuthoringComputedCalleeFixture.Box
            field_value::Int
            value::Int
            y::Int = begin
                local_box = deepcopy(box)
                local_box.value = field_value
                local_box.value
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(property_assignment).recipes,
        ).inputs) == (:box, :field_value)
        @test prepare(
            property_assignment; have = (:box, :field_value),
        )(AuthoringComputedCalleeFixture.Box(1), 9) == 9

        named_tuple_assignment = @kernel begin
            a::Int
            x::Int
            y::NamedTuple{(:a,:b),Tuple{Int,Int}} = (a = x, b = a)
            return y
        end
        # The pack recipe is one of several: automatic unpack edges (x = y.a,
        # a = y.b) share the graph, so select the recipe producing `y`.
        named_tuple_pack = only(filter(
            r -> any(o -> o.name === :y, r.outputs),
            kernel_graph(named_tuple_assignment).recipes,
        ))
        @test Set(v.name for v in named_tuple_pack.inputs) == Set((:a, :x))
        @test prepare(named_tuple_assignment)(3, 4) == (a = 4, b = 3)

        semicolon_named_tuple = @kernel begin
            a::Int
            x::Int
            y::NamedTuple{(:a,:b),Tuple{Int,Int}} = (; a = x, b = a)
            return y
        end
        semicolon_pack = only(filter(
            r -> any(o -> o.name === :y, r.outputs),
            kernel_graph(semicolon_named_tuple).recipes,
        ))
        @test Set(v.name for v in semicolon_pack.inputs) == Set((:a, :x))
        @test prepare(semicolon_named_tuple)(3, 4) == (a = 4, b = 3)

        destructuring_assignment = @kernel begin
            a::Int
            b::Int
            y::Int = begin
                (a, b) = (2, 3)
                a + b
            end
            return y
        end
        @test isempty(only(kernel_graph(destructuring_assignment).recipes).inputs)
        @test prepare(destructuring_assignment; have = ())() == 5

        mixed_assignment = @kernel begin
            source::Int
            @recipe (effectful = true) x::Int = source + 100
            y::Int = begin
                b = [0]
                (x, b[1]) = (2, 3)
                x + b[1]
            end
            return y
        end
        @test isempty(kernel_graph(mixed_assignment).recipes[2].inputs)
        @test prepare(mixed_assignment)(1) == 5

        typed_assignment = @kernel begin
            T::DataType
            y::Int = begin
                x::T = 2
                x
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(typed_assignment).recipes,
        ).inputs) == (:T,)
        @test prepare(typed_assignment)(Int) == 2

        initialized_typed_local = @kernel begin
            T::DataType
            y::Int = begin
                local x::T = 2
                x
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(initialized_typed_local).recipes,
        ).inputs) == (:T,)
        @test prepare(initialized_typed_local)(Int) == 2

        declared_typed_local = @kernel begin
            T::DataType
            y::Int = begin
                local x::T
                x = 2
                x
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(declared_typed_local).recipes,
        ).inputs) == (:T,)
        @test prepare(declared_typed_local)(Int) == 2

        one_branch_assignment = @kernel begin
            a::Int
            flag::Bool
            y::Int = begin
                if flag
                    a = 4
                end
                a + 1
            end
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(one_branch_assignment).recipes,
        ).inputs) == Set((:a, :flag))
        @test prepare(one_branch_assignment)(2, false) == 3
        @test prepare(one_branch_assignment)(2, true) == 5

        both_branch_assignment = @kernel begin
            a::Int
            flag::Bool
            y::Int = begin
                if flag
                    a = 4
                else
                    a = 5
                end
                a + 1
            end
            return y
        end
        @test Tuple(v.name for v in only(
            kernel_graph(both_branch_assignment).recipes,
        ).inputs) == (:flag,)
        @test prepare(both_branch_assignment; have = :flag)(true) == 5
        @test prepare(both_branch_assignment; have = :flag)(false) == 6

        read_before_branch_assignment = @kernel begin
            a::Int
            flag::Bool
            y::Int = begin
                before = a
                if flag
                    a = 4
                else
                    a = 5
                end
                before + a
            end
            return y
        end
        @test Set(v.name for v in only(
            kernel_graph(read_before_branch_assignment).recipes,
        ).inputs) == Set((:a, :flag))
        @test prepare(read_before_branch_assignment)(2, true) == 6
        @test prepare(read_before_branch_assignment)(2, false) == 7

        static_lambda = @kernel begin
            f::Function = (x::Base.Int -> x + 1)
            return f
        end
        static_function = prepare(static_lambda; have = ())()
        @test static_function(2) == 3

        lambda_binder_collision = @kernel begin
            source::Int
            @recipe (effectful = true) x::Int = source + 100
            f::Function = (x::Int -> x + 1)
            return f
        end
        @test isempty(kernel_graph(lambda_binder_collision).recipes[2].inputs)
        collision_function = prepare(lambda_binder_collision)(1)
        @test collision_function(2) == 3
    end

    @testset "control-flow and scoping forms in recipe bodies" begin
        # A recipe RHS is compiled into an opaque ordinary-Julia operation over
        # its free ports, so arbitrary control-flow and scoping forms run as
        # ordinary Julia. Free-port detection flows through them and a `catch`
        # variable colliding with a port is renamed hygienically.

        # try/catch: a port referenced only inside the try body is still a dep,
        # and the fallback path executes ordinary Julia.
        trycatch = @kernel tc(a, b) = begin
            r = try
                a + b
            catch
                zero(a)
            end
        end
        @test Tuple(v.name for v in kernel_graph(trycatch).recipes[1].inputs) == (:a, :b)
        @test prepare(trycatch)(1.0, 2.0) == 3.0

        # catch-variable hygiene: a port named `e` is not shadowed by `catch e`.
        catch_hygiene = @kernel ch(a, e) = begin
            r = try
                a + e
            catch e
                e
            end
        end
        @test Tuple(v.name for v in kernel_graph(catch_hygiene).recipes[1].inputs) == (:a, :e)
        @test prepare(catch_hygiene)(1.0, 2.0) == 3.0

        # try/finally.
        tryfinally = @kernel tf(a) = begin
            r = try
                a * 2
            finally
            end
        end
        @test prepare(tryfinally)(3.0) == 6.0

        # let binding referencing a port.
        letform = @kernel lf(a, b) = begin
            r = let t = a + b
                t * 2
            end
        end
        @test Tuple(v.name for v in kernel_graph(letform).recipes[1].inputs) == (:a, :b)
        @test prepare(letform)(1.0, 2.0) == 6.0

        # comprehension over a port.
        comprehension = @kernel cp(v) = begin
            r = [x^2 for x in v]
        end
        @test Tuple(v.name for v in kernel_graph(comprehension).recipes[1].inputs) == (:v,)
        @test prepare(comprehension)([1.0, 2.0, 3.0]) == [1.0, 4.0, 9.0]

        # do-block referencing a port.
        doblock = @kernel db(v) = begin
            r = map(v) do x
                x + 1
            end
        end
        @test Tuple(v.name for v in kernel_graph(doblock).recipes[1].inputs) == (:v,)
        @test prepare(doblock)([1.0, 2.0]) == [2.0, 3.0]
    end

    @testset "keywords and defaults on both sides of a semicolon" begin
        as_kernel, as_julia = AuthoringKeywordFixture.as_kernel, AuthoringKeywordFixture.as_julia
        same(statement) = isequal(Base.invokelatest(as_kernel(statement), 1.0, 2.0, 3.0),
                                  Base.invokelatest(as_julia(statement), 1.0, 2.0, 3.0))
        # A call takes the keywords before the `;` and those after it.
        for call in (:(weighed(b; k = a, l = c)), :(weighed(k = a, l = c, b)), :(weighed(k = a, b; l = c)),
                     :(weighed(k = a, b;)), :(weighed(l = a, b; k = a, REST...)),
                     :(weighed(k = a, weighed(k = a, b; l = c); l = weighed(k = c, a; l = b))),
                     :(sum(abs2, [a, b], init = c; dims = 1)))
            @test same(call)
        end
        # The later `REST...` replaces the `l` before the `;`, as in Julia.
        @test Base.invokelatest(as_kernel(:(weighed(l = a, b; k = a, REST...))), 1.0, 2.0, 3.0) == 312.0
        # A local function's `p = 2a` before the `;` is an optional positional argument.
        # A parameter `a` hides the input `a` in the body, not in the default `2a` before it.
        for (header, body, calls) in (
                (:(g(p = 2a)), :(p + 1), (:(g()), :(g(b)))),
                (:(g(p = 2a; q = 5.0)), :(p + 10q),
                 (:(g()), :(g(b)), :(g(b; q = c)), :(g(q = c, b)), :(g(; q = c)))),
                (:(g(o, p = 2o; q = 3p)), :(o + 10p + 100q), (:(g(b)), :(g(b, c)), :(g(b; q = c)))),
                (:(g(p = weighed(k = a, b; l = c); q = 5.0)), :(p + 10q), (:(g()), :(g(b)))),
                (:(g(p::T = 2a; q::Float64 = 5.0) where {T<:Real}), :(T(p + 10q)), (:(g()), :(g(b)))),
                (:(g(p = 2a; q = 5.0)::Float64), :(p + 10q), (:(g()), :(g(b)))),
                (:(g(p = 2a; a = 5.0)), :(p + 10a), (:(g()), :(g(b; a = c)))),
                (:(g(a = 5.0; q = a)), :(a + 10q), (:(g()), :(g(a)), :(g(a; q = c)))),
                (:(g(a = 2a)::Float64), :(a + 1), (:(g()), :(g(a)))),
                (:(g(; a = 5.0)), :(10a), (:(g()), :(g(a = c))))), call in calls
            @test same(Expr(:block, Expr(:(=), header, body), call))
            @test same(Expr(:block, Expr(:function, header, Expr(:block, body)), call))
        end
        @test same(quote g = function () b end; g() end)
        @test same(quote g = function (p; q = 5.0) p + q end; g(b) + g(b; q = c) end)
        # The function itself takes `p` by position only.
        @kernel gives_a_function(n, x) = begin
            r = begin
                weigh(p = 2n; n = 5.0) = p + 10n + x
                weigh
            end
        end
        weigh = prepare(gives_a_function)(1.0, 7.0)
        @test (weigh(), weigh(1.0), weigh(1.0; n = 1.0)) == (59.0, 58.0, 18.0)
        @test_throws MethodError weigh(p = 1.0)
    end

    @testset "pure named-port composition and explicit boundaries" begin
        base = @kernel begin
            x::Float64
            y::Float64 = x + 1
            return y
        end
        fragment = @kernel begin
            y::Float64
            diagnostic::Float64 = 2y
            return diagnostic
        end

        base_version = kernel_graph(base).version
        fragment_version = kernel_graph(fragment).version
        combined = merge(base, fragment)
        @test combined !== base
        @test kernel_graph(combined) !== kernel_graph(base)
        @test combined[:x] != base[:x]
        @test combined[:y] != fragment[:y]
        @test kernel_graph(base).version == base_version
        @test kernel_graph(fragment).version == fragment_version
        @test Tuple(v.name for v in inputs(combined)) == (:x,)
        @test Tuple(v.name for v in outputs(combined)) == (:y,)
        @test prepare(combined)(2.0) == 3.0
        @test prepare(combined; want = (:y, :diagnostic))(2.0) == (3.0, 6.0)

        replaced = merge(base, fragment; boundary = :fragment)
        @test Tuple(v.name for v in inputs(replaced)) == (:y,)
        @test Tuple(v.name for v in outputs(replaced)) == (:diagnostic,)
        @test prepare(replaced)(4.0) == 8.0
        @test_throws ArgumentError merge(base, fragment; boundary = :ambiguous)

        fragment_reordered = @kernel begin
            spare::Int
            y::Float64
            diagnostic::Float64 = 2y
            return diagnostic
        end
        combined_reordered = merge(base, fragment_reordered)
        @test prepare(combined_reordered; want = :diagnostic)(2.0) == 6.0

        mismatch_a = @kernel begin
            y::Int
            extra::Float64
        end
        mismatch_b = @kernel begin
            extra::Float64
            y::Int
        end
        message_a = try
            merge(base, mismatch_a)
            ""
        catch err
            sprint(showerror, err)
        end
        message_b = try
            merge(base, mismatch_b)
            ""
        catch err
            sprint(showerror, err)
        end
        @test message_a == message_b
        @test occursin("port :y", message_a)
        @test occursin("Float64", message_a)
        @test occursin("Int64", message_a)

        cse_base = @kernel begin
            x::Int
            @recipe (cse_key = :identity) a::Int = identity(x)
            @recipe (cse_key = :identity) b::Int = identity(x)
            return (a, b)
        end
        cse_fragment = @kernel begin
            b::Int
            doubled::Int = 2b
            return doubled
        end
        cse_combined = merge(cse_base, cse_fragment)
        @test canon_id(kernel_graph(cse_combined), cse_combined[:a].id) ==
              canon_id(kernel_graph(cse_combined), cse_combined[:b].id)
        @test prepare(cse_combined; want = :a)(3) == 3
        @test prepare(cse_combined; want = :b)(3) == 3
        @test prepare(cse_combined; want = :doubled)(3) == 6

        # Same merge, plain operations without an explicit cse_key
        # (planner-branch-a-380e2405): the shared `exp` still collapses.
        plain_merge_base = @kernel begin
            x::Float64
            y::Float64 = exp(x)
            return y
        end
        plain_merge_fragment = @kernel begin
            x::Float64
            y::Float64 = exp(x)
            z::Float64 = y + 1
            return z
        end
        plain_merged = merge(plain_merge_base, plain_merge_fragment)
        @test length(ReactiveKernels.producers_of(
            kernel_graph(plain_merged), plain_merged[:y].id,
        )) == 1
        @test prepare(plain_merged; want = :z)(1.0) == exp(1.0) + 1

        @testset "lowered exact calls retain composition identity" begin
            shadowed_binding = AuthoringShadowedCallIdentityFixture
            shadowed_before = shadowed_binding.make_before()
            independent_values = (prepare(shadowed_before)(0.3),
                                  prepare(shadowed_binding.after)(0.3))
            combined_shadow = merge(shadowed_before, shadowed_binding.after)
            @test prepare(combined_shadow; want = (:a, :b))(0.3) == independent_values

            # A whole-recipe call `a = call(x)` keeps the helper bound when
            # the kernel is defined, `@traceable` or not, so rebinding the
            # local afterwards does not change it.
            captured_binding = AuthoringCapturedCallBindingFixture
            captured_before = captured_binding.make_before()
            @test prepare(captured_before)(0.3) == 1.3
            @test prepare(captured_binding.after)(0.3) == 1.3
            combined_capture = merge(captured_before, captured_binding.after)
            @test prepare(combined_capture; want = (:a, :b))(0.3) == (1.3, 1.3)

            changed_binding = AuthoringChangingCallBindingFixture
            @test prepare(changed_binding.before)(0.3) == exp(0.3)
            @test prepare(changed_binding.after)(0.3) == sin(0.3)
            combined_binding = merge(changed_binding.before, changed_binding.after)
            @test prepare(combined_binding; want = (:a, :b))(0.3) ==
                  (exp(0.3), sin(0.3))

            qualified = @kernel begin
                x::Float64
                y::Float64 = Base.exp(x)
                return y
            end
            aliased = @kernel begin
                x::Float64
                y::Float64 = AuthoringLoweredCallFixture.exp_alias(x)
                return y
            end
            generated = @eval @kernel begin
                x::Float64
                y::Float64 = $(GlobalRef(Base, :exp))(x)
                return y
            end
            for fragment in (qualified, aliased, generated)
                shared = merge(plain_merge_base, fragment)
                @test length(ReactiveKernels.producers_of(
                    kernel_graph(shared), shared.y.id,
                )) == 1
                @test prepare(shared)(0.4) == exp(0.4)
            end

            cats = @kernel begin
                left::Vector{Float64}
                right::Vector{Float64}
                result::Matrix{Float64} = hcat(left, right)
                return result
            end
            same_cat = @kernel begin
                left::Vector{Float64}
                right::Vector{Float64}
                result::Matrix{Float64} = Base.hcat(left, right)
                return result
            end
            reversed_cat = @kernel begin
                left::Vector{Float64}
                right::Vector{Float64}
                result::Matrix{Float64} = hcat(right, left)
                return result
            end
            shared_cat = merge(cats, same_cat)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(shared_cat), shared_cat.result.id,
            )) == 1
            @test prepare(shared_cat)([1.0, 2.0], [3.0, 4.0]) == [1.0 3.0; 2.0 4.0]
            # Another argument order is another computation, which `merge`
            # refuses for one name (test_merge_definitions.jl).
            @test_throws ArgumentError merge(cats, reversed_cat)
            ordered_cat = merge(cats, reversed_cat; replace = (:result,))
            @test prepare(ordered_cat)([1.0, 2.0], [3.0, 4.0]) == [3.0 1.0; 4.0 2.0]

            cheaper = @kernel begin
                x::Float64
                @recipe (cost = 0.25) y::Float64 = exp(x)
                return y
            end
            alternatives = merge(plain_merge_base, cheaper)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(alternatives), alternatives.y.id,
            )) == 2
            @test plan(alternatives).cost == 0.25

            wider = @kernel begin
                x::Float64
                other::Any = exp(x)
                return other
            end
            typed = merge(plain_merge_base, wider)
            @test ReactiveKernels.canon_id(kernel_graph(typed), typed.y.id) !=
                  ReactiveKernels.canon_id(kernel_graph(typed), typed.other.id)
            @test prepare(typed; want = (:y, :other))(0.4) == (exp(0.4), exp(0.4))

            # Formula definitions and dynamic callees still have separate
            # provenance. An explicit key or effectful flag keeps its meaning.
            fused_a = @kernel begin
                x::Float64
                y::Float64 = exp(x) + 1
                return y
            end
            fused_b = @kernel begin
                x::Float64
                y::Float64 = exp(x) + 1
                return y
            end
            fused = merge(fused_a, fused_b)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(fused), fused.y.id,
            )) == 2
            mutable_a = @kernel begin
                x::Float64
                y::Float64 = AuthoringLoweredCallFixture.mutable_exp(x)
                return y
            end
            mutable_b = @kernel begin
                x::Float64
                y::Float64 = AuthoringLoweredCallFixture.mutable_exp(x)
                return y
            end
            dynamic = merge(mutable_a, mutable_b)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(dynamic), dynamic.y.id,
            )) == 2
            keyed = @kernel begin
                x::Float64
                @recipe (cse_key = :distinct_exp) y::Float64 = exp(x)
                return y
            end
            explicit = merge(plain_merge_base, keyed)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(explicit), explicit.y.id,
            )) == 2
            effectful = @kernel begin
                x::Float64
                @recipe (effectful = true) y::Float64 = exp(x)
                return y
            end
            effects = merge(effectful, effectful)
            @test length(ReactiveKernels.producers_of(
                kernel_graph(effects), effects.y.id,
            )) == 2
        end

        single_alias = @kernel begin
            x::Int
            @recipe (cost = 0) y::Int = x + 1
            @recipe (cost = 10, cse_key = :single_alias) a::Int = x + 10
            @recipe (cost = 10, cse_key = :single_alias) y = x + 10
            return y
        end
        single_alias_graph = kernel_graph(single_alias)
        @test sort(ReactiveKernels.producers_of(
            single_alias_graph, single_alias.y.id,
        )) == [1, 2]
        @test plan(single_alias).cost == 0
        @test prepare(single_alias)(2) == 3

        repeated_output = @kernel begin
            x::Int
            @recipe (cse_key = :repeated_output) y::Int = identity(x)
            @recipe (cse_key = :repeated_output) y = identity(x)
            return y
        end
        # Structural CSE still collapses the duplicate authored producers of
        # `y` to one; the second graph recipe is the automatic `identity`
        # inverse edge (`x = identity(y)`), which produces `x`, not `y`.
        @test count(
            r -> any(o -> o.name === :y, r.outputs),
            kernel_graph(repeated_output).recipes,
        ) == 1
        @test !haskey(kernel_graph(repeated_output).aliases, repeated_output.y.id)
        @test prepare(repeated_output)(3) == 3

        cheap_base = @kernel begin
            x::Int
            @recipe (cost = 0) y::Int = x + 1
            return y
        end
        alias_fragment = @kernel begin
            x::Int
            @recipe (cost = 10, cse_key = :expensive) a::Int = x + 10
            @recipe (cost = 10, cse_key = :expensive) y::Int = x + 10
            return y
        end
        alias_merged = merge(cheap_base, alias_fragment)
        alias_graph = kernel_graph(alias_merged)
        @test sort(ReactiveKernels.producers_of(
            alias_graph, alias_merged.y.id,
        )) == [1, 2]
        @test plan(alias_merged).cost == 0
        @test prepare(alias_merged)(2) == 3

        alias_reversed = merge(alias_fragment, cheap_base)
        reversed_graph = kernel_graph(alias_reversed)
        @test sort(ReactiveKernels.producers_of(
            reversed_graph, alias_reversed.y.id,
        )) == [1, 2]
        @test plan(alias_reversed; have = :x, want = :y).cost == 0
        @test prepare(alias_reversed; have = :x, want = :y)(2) == 3

        typed_base = @kernel begin
            x::Int
            @recipe (cse_key = :typed_cross_spec) a::Int = identity(x)
            return a
        end
        typed_fragment = @kernel begin
            x::Int
            @recipe (cse_key = :typed_cross_spec) b::String = string(x)
            return b
        end
        base_snapshot = (
            kernel_graph(typed_base).version,
            length(kernel_graph(typed_base).recipes),
            copy(kernel_graph(typed_base).producers),
            copy(kernel_graph(typed_base).aliases),
        )
        fragment_snapshot = (
            kernel_graph(typed_fragment).version,
            length(kernel_graph(typed_fragment).recipes),
            copy(kernel_graph(typed_fragment).producers),
            copy(kernel_graph(typed_fragment).aliases),
        )
        typed_messages = map(1:2) do _
            try
                merge(typed_base, typed_fragment)
                ""
            catch err
                @test err isa ArgumentError
                sprint(showerror, err)
            end
        end
        @test typed_messages[1] == typed_messages[2]
        @test occursin("structural CSE output type mismatch", typed_messages[1])
        @test occursin("position 1", typed_messages[1])
        @test base_snapshot == (
            kernel_graph(typed_base).version,
            length(kernel_graph(typed_base).recipes),
            kernel_graph(typed_base).producers,
            kernel_graph(typed_base).aliases,
        )
        @test fragment_snapshot == (
            kernel_graph(typed_fragment).version,
            length(kernel_graph(typed_fragment).recipes),
            kernel_graph(typed_fragment).producers,
            kernel_graph(typed_fragment).aliases,
        )
    end

    @testset "low-level equivalence and unchanged hot path" begin
        declarative = @kernel begin
            x::Float64
            a::Float64 = x + 1
            b::Float64 = 2a
            return b
        end

        low_graph = Graph()
        low_x = value!(low_graph, :x, Float64)
        low_a = value!(low_graph, :a, Float64)
        low_b = value!(low_graph, :b, Float64)
        add!(low_graph, low_x => low_a, x -> x + 1)
        add!(low_graph, low_a => low_b, a -> 2a)
        low_plan = plan(low_graph; have = (low_x,), want = (low_b,))
        authored_plan = plan(declarative)

        recipe_shape(r) = (
            Tuple(v.name for v in r.inputs),
            Tuple(v.name for v in r.outputs),
            r.cost,
            r.cse_key,
            r.effectful,
        )
        @test recipe_shape.(authored_plan.recipes) == recipe_shape.(low_plan.recipes)
        # Both bodies apply the same operation slots to the same values in the
        # same order. The declarative recipes carry their sources, which run
        # in the body (`inline_sources.jl`); the low-level graph's closures
        # have none, so they are called through their slots.
        function applications(ast)
            statements = filter(s -> s isa Expr && s.head === :(=), ast.args[2].args)
            map(statements) do statement
                rhs = statement.args[2]
                inlined = ReactiveKernels._inline_statement_call(rhs)
                inlined === nothing || return (statement.args[1], inlined...)
                (statement.args[1], ReactiveKernels._callable_slot(rhs.args[1]), rhs.args[2:end])
            end
        end
        @test applications(code_expr(authored_plan)) == applications(code_expr(low_plan)) ==
              [(:a, 1, Any[:x]), (:b, 2, Any[:a])]
        @test all(s -> !(s isa Expr && s.head === :(=)) ||
                       ReactiveKernels._inline_statement_call(s.args[2]) !== nothing,
                  code_expr(authored_plan).args[2].args)
        @test all(s -> !(s isa Expr && s.head === :(=)) || s.args[2].head === :call,
                  code_expr(low_plan).args[2].args)

        authored = prepare(authored_plan)
        low = prepare(low_plan)
        @test Tuple(v.name for v in inputs(authored)) == (:x,)
        @test Tuple(v.name for v in outputs(authored)) == (:b,)
        @test authored(2.0) == low(2.0) == 6.0

        allocated(k, x) = (k(x); @allocated k(x))
        allocated(authored, 2.0)
        allocated(low, 2.0)
        @test allocated(authored, 2.0) == 0
        @test allocated(low, 2.0) == 0
    end

    @testset "informative declaration errors" begin
        @test_throws ArgumentError @kernel begin
            x::Int
            x::Float64
        end
        untyped = @kernel begin
            x::Float64
            y = x + 1
        end
        @test ReactiveKernels.valtype(untyped.x) === Float64
        @test ReactiveKernels.valtype(untyped.y) === Any
        @test outputs(untyped) == (untyped.y,)

        typed_cse_error = try
            @kernel begin
                x::Int
                @recipe (cse_key = :claimed_same) a::Int = identity(x)
                @recipe (cse_key = :claimed_same) b::String = string(x)
                return b
            end
            nothing
        catch err
            err
        end
        @test typed_cse_error isa ArgumentError
        @test occursin(
            "structural CSE output type mismatch",
            sprint(showerror, typed_cse_error),
        )

        multi_output_type_error = try
            @kernel begin
                x::Int
                @recipe (cse_key = :typed_pair) (a::Int, b::String) = (x, string(x))
                @recipe (cse_key = :typed_pair) (c::Int, d::Int) = (x, x)
                return c
            end
            nothing
        catch err
            err
        end
        @test multi_output_type_error isa ArgumentError
        @test occursin("position 2", sprint(showerror, multi_output_type_error))

        invalid_signatures = (
            quote
                @kernel begin
                    T::DataType
                    y::Int = begin
                        f(x::T) = x + 1
                        f(2)
                    end
                    return y
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    y::Int = begin
                        function f(x::T)
                            x + 1
                        end
                        f(2)
                    end
                    return y
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    y::DataType = begin
                        f(x::Q) where {Q<:T} = Q
                        f(2)
                    end
                    return y
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    y::Int = begin
                        T = Int
                        f(x::T) = x + 1
                        f(2)
                    end
                    return y
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    y::Int = begin
                        local T = Int
                        function f(x::T)
                            x + 1
                        end
                        f(2)
                    end
                    return y
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    f::Function = (x::T -> x)
                    return f
                end
            end,
            quote
                @kernel begin
                    T::DataType
                    xs::Vector{Int}
                    y::Vector{Int} = map(xs) do x::T
                        x
                    end
                    return y
                end
            end,
        )
        for invalid in invalid_signatures
            signature_error = try
                macroexpand(@__MODULE__, invalid)
                nothing
            catch err
                err
            end
            @test signature_error isa ArgumentError
            @test occursin(
                "cannot appear in a nested local function signature annotation",
                sprint(showerror, signature_error),
            )
            @test occursin("runtime isa/convert", sprint(showerror, signature_error))
        end

        where_collision = @kernel begin
            S::DataType
            y::DataType = begin
                f(x::S) where S = S
                f(2)
            end
            return y
        end
        @test isempty(only(kernel_graph(where_collision).recipes).inputs)
        @test prepare(where_collision; have = ())() === Int
        @test_throws KeyError (@kernel begin x::Int end)[:missing]
    end
end

module AuthoringEndpointMetadataFixture
using ReactiveKernels, Test, Enzyme
const CALLS = Ref(0)
counted(x) = (CALLS[] += 1; x)
@kernel costed(scale::Float64) = begin
    evaluate(x::Float64)::Float64 = begin
        @recipe (cost = 4, cse_key = :expensive_endpoint) value::Float64 = x + scale
        @recipe (cost = 0.25, cse_key = :cheap_endpoint) value::Float64 = scale + x
        value
    end
end
@kernel keyed() = begin
    evaluate(x::Float64)::Float64 = begin
        @recipe (cse_key = :endpoint_identity) a::Float64 = identity(x)
        @recipe (cse_key = :endpoint_identity) b::Float64 = identity(x)
        a + b
    end
end
@kernel effectful() = begin
    evaluate(x::Float64)::Float64 = begin
        @recipe (cost = 0.5, cse_key = :endpoint_counter, effectful = true) a::Float64 = counted(x)
        @recipe (cost = 0.5, cse_key = :endpoint_counter, effectful = true) b::Float64 = counted(x)
        a + b
    end
end
@testset "endpoint recipe metadata survives lowering" begin
    spec = costed.evaluate
    graph = kernel_graph(spec)
    @test only(r.cost for r in graph.recipes if r.cse_key === :expensive_endpoint) == 4
    @test only(r.cost for r in graph.recipes if r.cse_key === :cheap_endpoint) == 0.25
    @test any(r -> r.cse_key === :cheap_endpoint,plan(spec).recipes)
    @test !any(r -> r.cse_key === :expensive_endpoint,plan(spec).recipes)
    k = prepare(spec)
    @test k(2.0,3.0) == 5.0
    @test first(first(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k),
        Enzyme.Active, Enzyme.Active(2.0), Enzyme.Const(3.0)))) == 1.0

    for (endpoint,effects) in ((keyed.evaluate,false),(effectful.evaluate,true))
        graph = kernel_graph(endpoint)
        a,b = endpoint[:evaluate__a],endpoint[:evaluate__b]
        @test (ReactiveKernels.canon_id(graph,a.id) == ReactiveKernels.canon_id(graph,b.id)) == !effects
        recipes = filter(r -> r.cse_key === (effects ? :endpoint_counter : :endpoint_identity),graph.recipes)
        @test !isempty(recipes)
        @test all(r -> r.effectful == effects,recipes)
        effects && @test all(r -> r.cost == 0.5,recipes)
        CALLS[] = 0
        if effects
            # Match top-level effectful metadata: pure planning excludes these
            # recipes, rather than merging or executing the two calls.
            @test_throws PlanningError prepare(endpoint)
        else
            @test prepare(endpoint)(3.0) == 6.0
        end
        @test CALLS[] == 0
    end
end
end

# As in Julia, an input, a local name or the variable of a loop hides a module or a kernel object
# of its name, so `Mod.child(x)` and `D.logpdf(z)` go through that value and never to a kernel.
module HiddenModuleFixture
using ReactiveKernels
module Mod
using ReactiveKernels
@kernel child(x::Any) = begin; r = 2.0; return r; end
@kernel shifted(x::Any, y::Float64) = begin; r = 2.0 + y; return r; end
end
struct Own; child::Function; shifted::Function; end
@kernel statement(Mod::Own) = begin; r = Mod.child(Mod); return r; end
@kernel two_arguments(Mod::Own) = begin; y::Float64 = 0.5; r = Mod.shifted(Mod, y); return r; end
@kernel in_expression(Mod::Own) = begin; r = Mod.child(Mod) + 1.0; return r; end
@kernel in_plate(Mod::Own) = begin
    v = plate([1.0, 2.0]) do x
        Mod.child(x)
    end
    r = sum(v)
    return r
end
@kernel local_name(own::Own) = begin; Mod = own; r = Mod.child(Mod); return r; end
@kernel loop_variable(own::Own) = begin; r = sum(Mod.child(1.0) for Mod in (own, own)); return r; end
@kernel of_module(x::Float64) = begin; r = Mod.child(x); return r; end
@kernel in_branch(Mod::Own) = begin
    v = plate([1.0, 2.0]) do x
        x > 1.5 ? Mod.child(x) : 0.0
    end
    r = sum(v)
    return r
end

@kernel D() = begin; logpdf(z::Float64)::Float64 = 2.0; end
@kernel E(a::Float64) = begin; logpdf(z::Float64)::Float64 = 2.0 + a; end
struct Density; logpdf::Function; end
@kernel object_input(D::Density) = begin; z::Float64 = 1.0; r = D.logpdf(z); return r; end
@kernel object_made(E::Function) = begin; a::Float64 = 0.5; z::Float64 = 1.0; r = E(a).logpdf(z); return r; end
@kernel object_local(own::Density) = begin; z::Float64 = 1.0; D = own; r = D.logpdf(z); return r; end
@kernel object_in_branch(D::Density) = begin
    v = plate([1.0, 2.0]) do x
        x > 1.5 ? D.logpdf(x) : 0.0
    end
    r = sum(v)
    return r
end
@kernel of_object(z::Float64) = begin; r = D.logpdf(z) + E(0.5).logpdf(z); return r; end
end

@testset "a value hides the module or the kernel object of its name in a call through it" begin
    own = HiddenModuleFixture.Own(_ -> 7.0, (_, y) -> 7.0 + y)
    for (name, want) in ((:statement, 7.0), (:two_arguments, 7.5), (:in_expression, 8.0),
                         (:in_plate, 14.0), (:local_name, 7.0), (:loop_variable, 14.0), (:in_branch, 7.0))
        @test (name, prepare(getfield(HiddenModuleFixture, name))(own)) == (name, want)
    end
    @test prepare(HiddenModuleFixture.of_module)(1.0) == 2.0
    density = HiddenModuleFixture.Density(_ -> 7.0)
    for (name, given, want) in ((:object_input, density, 7.0), (:object_local, density, 7.0), (:object_in_branch, density, 7.0),
                                (:object_made, a -> HiddenModuleFixture.Density(_ -> 7.0 + a), 7.5))
        @test (name, prepare(getfield(HiddenModuleFixture, name))(given)) == (name, want)
    end
    @test prepare(HiddenModuleFixture.of_object)(1.0) == 4.5
end
