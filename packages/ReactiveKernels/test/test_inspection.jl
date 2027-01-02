module InspectionTests

using ReactiveKernels, Test
import ReactiveKernels.Emission: is_record_type, has_recorded_source

module Child
using ReactiveKernels
adjust(x) = error("inspection ran the child's helper")
const bias = 42
function build(weights)
    local bias
    @kernel weighted(x, y) = begin
        product = adjust(y) * weights[1]
        result = product + x + bias
    end
    weighted, b -> (bias = b)
end
const weights = [3]
const weighted, set_bias = build(weights)
end
using .Child: weighted
adjust(x) = -x
@kernel outer(a, b) = begin
    combined = weighted(b, a)
end

@testset "a child's equations keep their scope and input spellings" begin
    equations() = [recipe_source(entry.recipe) for entry in recipe_inventory(outer)]
    product = only(filter(s -> s.body == :(adjust(y) * weights[1]), equations()))
    @test product.mod === Child
    @test getglobal(product.mod, :adjust) === Child.adjust
    @test product.names == [:y]
    @test product.captures.weights === Child.weights
    @test isempty(product.reassigned)
    result() = only(filter(s -> s.body == :(product + x + bias), equations()))
    @test result().names == [:product, :x]
    @test result().mod === Child
    @test result().unassigned == [:bias]
    @test result().reassigned == [:bias]
    @test !haskey(result().captures, :bias)
    Child.set_bias(nothing)
    @test result().captures.bias === nothing
    @test isempty(result().unassigned)
    @test result().reassigned == [:bias]
    Child.set_bias(7)
    @test result().captures.bias == 7
    graph = Graph()
    add!(graph, value!(graph, :x, Int) => value!(graph, :y, Int), identity)
    @test recipe_source(only(recipe_inventory(graph)).recipe) === nothing
end

@kernel guarded(a, b) = begin
    result = a > 0 ? weighted(b, a) : b
end

@testset "an equation embedded in a lazy arm" begin
    function inspect!(found, x)
        x isa Expr || return
        if x.head === :call && first(x.args) isa QuoteNode
            op, n = first(x.args).value, length(x.args) - 1
            info = recipe_source(op, n)
            if info !== nothing
                @test recipe_source(op, n + 1) === nothing
                push!(found, info)
            end
        end
        foreach(a -> inspect!(found, a), x.args)
    end
    found = NamedTuple[]
    inspect!(found, recipe_source(only(recipe_inventory(guarded)).recipe).body)
    product = only(filter(s -> s.body == :(adjust(y) * weights[1]), found))
    @test product.names == [:y]
    @test product.mod === Child
    @test product.captures.weights === Child.weights
    @test recipe_source(identity, 1) === nothing
end

const calls = Ref(0)
counted(x) = (calls[] += 1; x)
@kernel options(x, y = counted(x); scale, shift = y + scale) = begin
    result = scale * x + shift
end
@kernel family(a) = begin
    offset(x) = a + x
end

@testset "bindings of an authored call" begin
    bindings = call_bindings(options, :(options(counted(z); scale = factor)))
    @test calls[] == 0
    @test [b.name for b in bindings] == [:x, :y, :scale, :shift]
    @test [b.keyword for b in bindings] == [false, false, true, true]
    @test [b.omitted for b in bindings] == [false, true, false, true]
    @test bindings[1].expression == :(counted(z))
    @test bindings[3].expression === :factor
    @test bindings[2].expression === bindings[1].provider === nothing
    @test applicable(bindings[2].provider, 2)
    @test Base.promote_op(bindings[4].provider, Int, Float64, Int) === Float64
    @test calls[] == 0
    # A separate, deliberate call verifies what the provider reads.
    @test bindings[4].provider(100, 4, 7) == 11
    # A reassignment prevents splicing the child, but its bindings are known.
    rhs = :(x = z; counted(x))
    for call in (:(options(x; scale = $rhs)), :(options(scale = $rhs, x)))
        args = call_bindings(options, call)
        @test args[1].expression === :x
        @test args[3].expression === rhs
        @test [b.omitted for b in args] == [false, true, false, true]
    end
    @test call_bindings(options, :(options(xs...; scale = $rhs))) === nothing
    @test calls[] == 0
    all_given = call_bindings(options, :(options((a, b)...; shift = 2, scale)))
    @test [b.expression for b in all_given] == [:a, :b, :scale, 2]
    literal = call_bindings(options, Expr(:call, :options, :a, nothing, Expr(:kw, :scale, 1)))[2]
    @test !literal.omitted && literal.expression === nothing
    @test call_bindings(options, :(options(args...; scale))) === nothing
    @test call_bindings(options, :(options(x; kws...))) === nothing
    @test call_bindings(family.offset, :(offset(x))) === nothing
    @test_throws "leaves out the keyword `scale`" call_bindings(options, :(options(a)))
    @test_throws "takes `x` by position" call_bindings(options, :(options(; x, scale)))
    @test_throws "gives the keyword `scale` twice" call_bindings(options, :(options(a, scale=1; scale=2)))
    @test_throws "does not take" call_bindings(options, :(options(a; wrong=2)))
    @test_throws "takes 1 to 2" call_bindings(options, :(options(a, b, c; scale)))
end

@testset "writes visible in one statement" begin
    writes(x) = statement_writes(x, @__MODULE__, (:a, :b))
    @test writes(:(begin c = a; d = view(c, 1:3); d[1] = 0; a[2] += 1 end)) == [:a]
    @test writes(:(begin c = a[:]; c[1] = 0 end)) == Symbol[]
    @test writes(:(a[:] .= b)) == [:a]
    @test statement_writes(:(fill!(a[i], 1)), @__MODULE__, (:a,), (:i,)) == [:a]
    @test Set(writes(:(begin c = flag ? a : b; fill!(c, 1) end))) == Set((:a, :b))
    @test isempty(writes(:(counted(a))))
    @test calls[] == 0
end

struct Row
    x::Int
end
struct Table
    rows::Vector{Row}
end
struct Column <: AbstractVector{Int}
    entries::Vector{Int}
end
mutable struct MutableRow
    x::Int
end
@testset "record storage is a property of each type" begin
    @test is_record_type(Table)
    rows = fieldtype(Table, :rows)
    @test !is_record_type(rows)
    @test is_record_type(eltype(rows))
    @test is_record_type(Column)
    @test !any(is_record_type, (Int, AbstractVector, MutableRow, Tuple{Row}, @NamedTuple{x::Int}))
end

@traceable plain(x) = counted(x)
plain(x::Vector) = length(x)
@traceable scaled(x; by = counted(2)) = x * by
scaled(x::Vector) = length(x)
@traceable required(x; scale) = x * scale
@traceable clash(x::Int, y) = x
clash(x, y::Int) = y
@traceable crossing(x::Int, y) = x
@traceable crossing(x, y::Int) = y
crossing(x::Int, y::Int) = x + y
@traceable forward(x, amount = 1; by = 2) = x + by * amount
forward(x::Int, amount::Int; by = 2) = x - by * amount
@traceable typed(x::Vector{T}; by::T = one(T)) where {T} = x .* by
@traceable tied(x::T, y::T; by = 1) where {T<:Real} = (x + y) * by
@traceable two(xs::Vararg{Int,2}; by = 1) = sum(xs) * by
const annotations = Ref(0)
argument_type() = (annotations[] += 1; Int)
@traceable annotated(x::argument_type(); by = 1) = x + by
@traceable replaced(x::Int) = x
@traceable changed(x::Int; by = 1) = x + by
const recorded_world = Base.get_world_counter()
replaced(x::Int) = -x
changed(x::Int; by = 1) = x - by

@testset "only the selected method can supply a formula" begin
    vector, matrix = (Vector{Int},), (Matrix{Int},)
    @test has_recorded_source(plain, matrix) === true
    @test has_recorded_source(plain, vector) === false
    @test has_recorded_source(scaled, matrix) === true
    @test has_recorded_source(scaled, vector) === false
    @test has_recorded_source(scaled, vector; keywords = (by = Int,)) === true
    @test has_recorded_source(typed, vector; keywords = (by = Int,)) === true
    for f in (tied, two)
        @test has_recorded_source(f, Tuple{Int,Int}; keywords = (by = Int,)) === true
        record = ReactiveKernels._traceable_keyword_source(typeof(f), Int, Int)
        @test record[8] == which(Core.kwcall, Tuple{typeof((by = 1,)),typeof(f),Int,Int}).sig
    end
    @test has_recorded_source(tied, Any[Int, Float64]) === nothing
    before = annotations[]
    @test has_recorded_source(annotated, (Int,); keywords = (by = Int,)) === true
    @test annotations[] == before
    @test has_recorded_source(required, (Int,)) !== true
    @test has_recorded_source(required, (Int,); keywords = (scale = Int,)) === true
    @test has_recorded_source(scaled, matrix; keywords = (extra = Int,)) !== true
    @test has_recorded_source(plain, (Any,)) === nothing
    @test has_recorded_source(clash, (Int, Int)) === nothing
    @test has_recorded_source(clash, (Int, Float64)) === true
    @test has_recorded_source(clash, (Float64, Float64)) === nothing
    @test has_recorded_source(crossing, (Int, Int)) === nothing
    @test has_recorded_source(forward, (Int,)) === nothing
    @test has_recorded_source(forward, (Int,); keywords = (by = Int,)) === nothing
    @test has_recorded_source(forward, (Int, Int)) === false
    @test has_recorded_source(forward, (Float64, Int)) === true
    @test Base.invoke_in_world(recorded_world, has_recorded_source, replaced, (Int,)) === true
    @test has_recorded_source(replaced, (Int,)) !== true
    @test has_recorded_source(changed, (Int,)) !== true
    @test has_recorded_source(changed, (Int,); keywords = (by = Int,)) !== true
    @test calls[] == 0
end

end
