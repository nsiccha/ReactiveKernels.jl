module TestEmission

import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, Test
import ReactiveKernelsJS
using ReactiveKernels.Emission
const RK = ReactiveKernels

struct Refused <: Exception
    message::String
end
refuse(parts...) = throw(Refused(string(parts...)))

@kernel shifted(x::Vector{Float64}, a::Float64) = begin
    y = a .* x .+ 1.0
end

# A target of its own: the shared readers and the questions of the stable
# rewrites need no other target.
struct Scope
    values::Dict{Any,Any}
end
Emission.translated_value(s::Scope, g::Graph, v::Value) = get(s.values, canon_id(g, v.id), nothing)
Emission.enclosing_value(::Scope, ::Graph, ::Value) = nothing
Emission.translated_type(::Scope, x) = typeof(x)

struct OtherTarget <: Emission.Target end
Emission.emission(::OtherTarget, ::typeof(cpp_header), p::Plan; name = :kernel) = "header of $name"

# The value of a chain, and the operands it computed in their order. Each operand is a
# name, a call, or a call that gives the name before or after it another value first.
module Chains
Base.Experimental.@compiler_options compile=min optimize=0 infer=false
const COMPUTED = Int[]
computed(k, v) = (push!(COMPUTED, k); v)
function run_chain(ex, values)
    names = [Symbol(:x, k) for k in eachindex(values)]
    f = @eval (() -> (let; $((:($n = $v) for (n, v) in zip(names, values))...); $ex; end))
    empty!(COMPUTED)
    value = Base.invokelatest(f)
    value, copy(COMPUTED)
end
function chain(operators, kinds)
    n = length(kinds)
    operand(k) = kinds[k] === :name ? Symbol(:x, k) : kinds[k] === :call ? :(computed($k, $(Symbol(:x, k)))) :
        :(($(Symbol(:x, mod1(kinds[k] === :before ? k - 1 : k + 1, n))) = 2; computed($k, $(Symbol(:x, k)))))
    Expr(:comparison, operand(1), (x for k in 2:n for x in (operators[k-1], operand(k)))...)
end
end
@testset "dotted chains are computed as Julia computes them" begin
    for (n, kinds) in ((3, (:name, :call, :before, :after)), (4, (:name, :call)), (5, (:call,)))
        differ = Any[]
        for operators in Iterators.product(fill((:<, :.<), n - 1)...), ks in Iterators.product(fill(kinds, n)...)
            :.< in operators || continue
            # Before 1.14, Julia reads a value that was never set where the first of these fails.
            unset = VERSION < v"1.14-" && operators in ((:<, :<, :<, :.<), (:<, :<, :.<, :.<))
            for values in (unset ? (1:n,) : (1:n, n:-1:1, [1; n:-1:2]))
                ex = Chains.chain(operators, ks)
                Chains.run_chain(written_comparisons(ex), values) == Chains.run_chain(ex, values) || push!(differ, (ex, values))
            end
        end
        @test isempty(differ)
    end
end

@testset "Emission" begin
    @testset "expressions" begin
        call = :(map(xs; init = 0) do x
            x + a
        end)
        desugared = without_line_numbers(desugar_do(call.args...))
        @test desugared == without_line_numbers(:(map((x,) -> x + a, xs; init = 0)))
        @test symbols_read!(Symbol[], desugared) == [:map, :+, :a, :xs]
        @testset "call_order is the order in which Julia computes the arguments of a call" begin
            pass(positional...; one = nothing, two = nothing, three = nothing) = (positional, one, two, three)
            # The last assigns every name that the others read.
            forms(v) = Any[:k, :(p.a), :(t...), :(p.t...), :(k + 1), :((k = $v; p = (; a = $v, t = ($v, $v)); t = ($v,); 10 * $v))]
            places = (:positional, :before, :after)
            start(body) = :(let k = 1, p = (; a = 1, t = (1, 1)), t = (1,); $(body...) end)
            different = Expr[]
            for at in Iterators.product(places, places, places), form in Iterators.product(1:6, 1:6, 1:6)
                values = Any[forms(10i)[form[i]] for i in 1:3]
                any(i -> at[i] !== :positional && Meta.isexpr(values[i], :...), 1:3) && continue
                keyword(i) = Expr(:kw, (:one, :two, :three)[i], values[i])
                after = Any[keyword(i) for i in 1:3 if at[i] === :after]
                arguments = Any[at[i] === :before ? keyword(i) : values[i] for i in 1:3 if at[i] !== :after]
                isempty(after) || pushfirst!(arguments, Expr(:parameters, after...))
                # The same call with each argument computed ahead of it, in that order.
                listed = [filter(i -> at[i] === place, 1:3) for place in places]
                order = vcat(listed...)[call_order(arguments)]
                name(i) = Symbol(:argument, i)
                ahead = Any[:($(name(i)) = $(Meta.isexpr(values[i], :...) ? values[i].args[1] : values[i])) for i in order]
                passed = Any[Meta.isexpr(values[i], :...) ? :($(name(i))...) : name(i) for i in listed[1]]
                named = Expr(:parameters, (Expr(:kw, (:one, :two, :three)[i], name(i)) for i in [listed[2]; listed[3]])...)
                call = Expr(:call, pass, arguments...)
                Core.eval(@__MODULE__, start(Any[call])) == Core.eval(@__MODULE__, start(Any[ahead; Expr(:call, pass, named, passed...)])) ||
                    push!(different, call)
            end
            @test isempty(different)
        end
        # Only the arguments broadcast. Every keyword's value but a literal gets a name.
        parts = dotted_keywords(refuse, :(f.(x, k = g(x); l, m = 2)))
        @test parts.operands == [:x]
        @test last.(parts.keywords) == [:(g(x)), :l]
        # Julia reads an argument that is a name last.
        @test parts.order == [2, 3, 1]
        @test dotted_keywords(refuse, :(f.(x, 2x, 3; k))).order == [2, 3, 4, 1]
        k, l = first.(parts.keywords)
        element = only(parts.lambda.args[1].args)
        @test allunique([k, l, element, :f, :x, :g, :k, :l, :m])
        @test parts.lambda.args[2] == :(f($element; k = $k, l = $l, m = 2))
        @test all(ex -> dotted_keywords(refuse, ex) === nothing, (:x, :(f.(x)), :(f(x; k = 1)), :(x.k), :(x .+ 1)))
        @test_throws Refused dotted_keywords(refuse, :(f.(x; k...)))
        @test_throws Refused dotted_keywords(refuse, :(f.(x...; k = 1)))
        # A dotted chain (snag `jax-and-cpp-sour-45e4ef5c`).
        @test written_comparisons(:(w .* (0 .< w .<= b))) == :(w .* ((0 .< w) .& (w .<= b)))
        @test written_comparisons(:(a < b < c .< d)) == :((a < b < c) .& (c .< d))
        m = Symbol("compared#1")
        @test written_comparisons(:(a .< f(b) .< c)) == Expr(:block, :($m = f(b)), :((a .< $m) .& ($m .< c)))
        @test all(ex -> written_comparisons(ex) === ex, (:x, :(a < b < c), :(a .< b), :(@. a .< b .< c), :(:(a .< b .< c))))
        @test binder_names!(Set{Symbol}(), :((a, (; b, c::Int)))) == Set([:a, :b, :c])
        @test splice_static_parameters(:(exp(k * x)), (; k = 2)) == :(exp(2 * x))
        @test splice_static_parameters(:(k = 1; k), (; k = 2)) == :(k = 1; k)
    end
    @testset "the code of an operation" begin
        op = only(r.op for r in shifted.graph.recipes if r.op isa RK._KernelSourceOp)
        params, body, captures = operation_body(refuse, op.f)
        @test length(params) == 2
        @test issubset(params, symbols_read!(Symbol[], body))
        @test captured_values(op.f) === op.f.captures
        @test record_module(op.f) isa Module
        # Each target refuses in its own words.
        @test_throws Refused("an embedded operation `$(typeof(sin))` without its source") operation_body(refuse, sin)
        @test_throws CppEmissionError RK.Emission.operation_body(
            (parts...) -> throw(CppEmissionError(string(parts...))), sin)
        # A record written inside a program's text, as a nested source operation
        # is, without the body it should carry: the C++ printer raises its own
        # error (it was the JAX printer's before).
        record = Expr(:call, RK._KernelSource, Expr(:call, NamedTuple{(:c,)}, Expr(:tuple, :x)),
                      QuoteNode(nothing), nothing)
        bodiless = KernelSpec(:(bodiless(x::Float64) = begin
            y::Float64 = $record(x)
        end); mod = @__MODULE__)
        err = try cpp_source(bodiless) catch e; e end
        @test err isa CppEmissionError
        @test occursin("source Julia owns has no generated body", sprint(showerror, err))
    end
    @testset "the generators of a function built from an expression" begin
        # As written: without the module of a name, the number of a local and blocks of one statement.
        plain(ex) = ex
        plain(ex::GlobalRef) = ex.name
        plain(ex::Symbol) = Symbol(replace(String(ex), r"^#(.+)#\d+$" => s"\1"))
        plain(ex::Expr) = Meta.isexpr(ex, :block, 1) ? plain(only(ex.args)) : Expr(ex.head, map(plain, ex.args)...)
        for def in (:(f(x) = [2v for v in x]), :(f(x) = sum(abs(v) for v in 2 .* x)),
                    :(f(x) = Float64[v for v in x if v > 0]), :(f(x) = [v * w for v in x, w in 1:2]),
                    :(f(x) = [v * w for v in x for w in 1:v]), :(f(x) = sum(sum(v * w for w in x) for v in x)),
                    :(f(x) = begin s = 2.0; [let s = v; s + 1 end + s for v in x] end), :(f(x) = sum(x)))
            f = getfield(compile_helper(def; mod = @__MODULE__), :target)
            _, body, _ = operation_body(refuse, f)
            @test plain(without_line_numbers(written_generators(refuse, body, record_module(f)))) ==
                  plain(without_line_numbers(def.args[2]))
        end
        # A generator over a function that is no record of the expression's stays a call.
        call = :($(GlobalRef(Base, :Generator))(g, x))
        @test written_generators(refuse, call, @__MODULE__) == call
    end
    @testset "the written source of an operation that makes a function" begin
        kernel(body) = KernelSpec(:(made(x::Vector{Float64}, a::Float64) = begin y = $body end); mod = @__MODULE__, bindings = (; f = abs2))
        for body in (:([a * f(v) for v in x]), :(map(v -> f(v) + a, x)), :(a > 0 ? [f(v) for v in x] : x))
            r = only(plan(kernel(body); have = (:x, :a), want = :y).recipes)
            names, source, captures, mod = written_operation(refuse, r.op, r.source)
            @test source === r.source
            @test issetequal(names, (:x, :a)) && length(names) == length(r.inputs)
            @test captures.f === abs2 && mod === @__MODULE__
            # Without the recipe's source there is only the generated body.
            @test written_operation(refuse, r.op, nothing) === nothing
        end
        r = only(plan(kernel(:(f(a) .* x)); have = (:x, :a), want = :y).recipes)
        @test written_operation(refuse, r.op, r.source) === nothing
    end
    @testset "a branch is read as a whole where a part is a closure" begin
        branch(body, build) = only(plan(build(:(chosen(x::Vector{Float64}, a::Float64) = begin y = $body end));
            have = (:x, :a), want = :y).recipes)
        authored(def) = Core.eval(@__MODULE__, :(@kernel $def))
        built(def) = KernelSpec(def; mod = @__MODULE__)
        whole(r, source = r.source) = translates_whole_branch(r.op.f, source)
        for build in (authored, built)
            @test whole(branch(:(a > 0 ? [v * a for v in x] : x), build))
            @test !whole(branch(:(a > 0 ? x .* a : x), build))
        end
        # A function of a `@kernel` is Julia's own. One in an expression has its record in the arm.
        r = branch(:(a > 0 ? map(v -> v * a, x) : x), authored)
        @test whole(r)
        @test !whole(r, nothing)
        names, source, captures = operation_body(refuse, r.op.f.call, r.source)
        @test source === r.source && issetequal(names, (:x, :a)) && isempty(captures)
    end
    @testset "stable rewrites ask the target" begin
        p = plan(shifted; have = (:x, :a), want = :y)
        x = p.have[1]
        scope = Scope(Dict{Any,Any}(canon_id(p.graph, x.id) => [1.0]))
        @test Emission.translated_value(scope, p.graph, x) == [1.0]
        @test Emission.translated_value(scope, p.graph, only(p.want)) === nothing
    end
    @testset "a source value of a target is copied with its modules shared" begin
        f = ReactiveKernelsCpp._CppClosure(:(x -> $(GlobalRef(Base, :sin))(x)), [:x], Any[nothing],
                           :($(Base).sin(x)), Main, nothing, Symbol[], Any[])
        g = deepcopy(f)
        @test g.body == f.body && g.body !== f.body
        @test g.source_module === Main
        # Equal functions are one key of the C++ translator, alone and inside
        # the values that hold them; a different literal type is another key.
        key(x) = (e = ReactiveKernelsCpp._CppEqual(x); (e, hash(e)))
        for wrap in (identity, x -> (x, 1), x -> Any[x, "a"], x -> Expr(:call, x, 2),
                     x -> QuoteNode(x), x -> (; inner = (x,)))
            (a, ha), (b, hb) = key(wrap(f)), key(wrap(g))
            @test isequal(a, b) && ha == hb
        end
        @test !isequal(ReactiveKernelsCpp._CppEqual((f, 1)), ReactiveKernelsCpp._CppEqual((g, 1.0)))
        @test length(Dict(ReactiveKernelsCpp._CppEqual(f) => 1, ReactiveKernelsCpp._CppEqual(g) => 2)) == 1
    end
    @testset "Python names" begin
        used = Set{String}()
        @test python_identifier(used, :x) == "x" && python_identifier(used, :x) == "x_2"
        @test python_identifier(used, :lambda) == "lambda_" && "lambda" in PYTHON_RESERVED
        @test python_identifier(used, Symbol("2a!")) == "v_2a"
        @test python_parameter(used, :_y) == "_y"          # an identifier keeps its spelling
        @test python_parameter(used, :class) == "class_"
        @test ReactiveKernelsJAX._jax_identifier === python_identifier
    end
    @testset "requests" begin
        # A target of another package answers through the one entry function.
        p = plan(shifted; have = (:x, :a), want = :y)
        @test Emission.emit(OtherTarget(), cpp_header, p; name = :f) == "header of f"
        Emission.register_target!(:other, OtherTarget())
        @test Emission.emit(:other, cpp_header, p) == "header of kernel"
        @test has_target(:other) && has_target(:jax)
        delete!(Emission.TARGETS, :other)
        @test !has_target(:other)
        # Without its back end a request says which package to load.
        jax = Emission.TARGETS[:jax]
        delete!(Emission.TARGETS, :jax)
        try
            @test_throws Emission.MissingTargetError(:jax, :jax_source) jax_source(shifted)
            message = sprint(showerror, Emission.MissingTargetError(:jax, :jax_source))
            @test occursin("`jax_source`", message) && occursin("using ReactiveKernelsJAX", message)
        finally
            Emission.register_target!(:jax, jax)
        end
        @test_throws Emission.MissingTargetError Emission.emit(:nowhere, cpp_header, p)
        # The public functions answer with their own types.
        @test jax_source(shifted) isa JAXSource
        @test cpp_source(shifted) isa String
        @test cpp_header(shifted; runtime = :portable) == cpp_header(cpp_entry(shifted).source)
        @test RK.js_source(shifted) isa String
        @test Base.return_types(jax_source, Tuple{KernelSpec}) == [JAXSource]
    end
    # The private names of the JAX files forward for packages that use them.
    @test ReactiveKernelsJAX._translate_in_latest_world === in_latest_world
    @test ReactiveKernelsJAX._jax_internal_function === is_internal_function
end

end
