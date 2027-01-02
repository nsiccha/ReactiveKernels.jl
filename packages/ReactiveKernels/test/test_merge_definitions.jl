# One name, one computation, across merged kernels: `merge` and `compose` refuse
# two different computations of a name (user decision
# 2026-12-23T10-28-49-692-10qox43), and `replace` picks the later one.
module MergeDefinitionsTests
using ReactiveKernels, Test
import ReactiveKernels as RK

module Other
using ReactiveKernels
scale(x) = 3x
@kernel written(x::Float64) = begin
    y::Float64 = scale(x) + 1
end
@kernel dotted_macro(xs::Vector{Float64}) = begin
    y::Vector{Float64} = @. scale(xs) + 1
end
end
scale(x) = 2x

@kernel model(x::Float64) = begin
    y::Float64 = exp(x)
    total::Float64 = 2y
end
@kernel linear(x::Float64) = begin
    y::Float64 = 1 + x
end
@kernel linear_steps(x::Float64) = begin
    half::Float64 = 0.5x
    y::Float64 = 1 + 2half
end
@kernel pair(x::Float64) = begin
    p::Float64 = exp(x)
    q::Float64 = p
    k::Float64 = 2q
    return p, k, q
end
value(k, want, args...; kw...) = prepare(k; want, kw...)(args...)
message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

@testset "a name computed in two ways is refused" begin
    for (a, b) in ((model, linear), (linear, model), (model, linear_steps), (linear_steps, model))
        @test_throws ArgumentError merge(a, b)
        @test_throws ArgumentError compose(a, b)
    end
    text = message(() -> merge(model, linear))
    @test occursin("`y` is `exp(x)` in the first kernel and `1 + x` in the second", text)
    @test occursin("replace = (:y,)", text)
    @kernel third(x::Float64) = begin
        z::Float64 = x
    end
    @test occursin("in the third", message(() -> compose(model, third, linear)))
    # The unnamed result is a value like any other.
    @kernel double(x::Float64) = begin
        return 2x
    end
    @kernel triple(x::Float64) = begin
        return 3x
    end
    @test occursin("the unnamed result", message(() -> merge(double, triple)))
    # Aliases of two inputs, which joining would have made one input.
    @kernel from_a(a::Float64, b::Float64) = begin
        y::Float64 = a
    end
    @kernel from_b(a::Float64, b::Float64) = begin
        y::Float64 = b
    end
    @test_throws ArgumentError merge(from_a, from_b)
    # Results of two called kernels.
    @kernel calls_double(x::Float64) = begin
        y = double(x)
    end
    @kernel calls_triple(x::Float64) = begin
        y = triple(x)
    end
    @test_throws ArgumentError merge(calls_double, calls_triple)
    # The names of a merged, renamed or record-reading kernel stay assigned.
    @kernel extra(x::Float64) = begin
        w::Float64 = x - 1
    end
    @test_throws ArgumentError merge(merge(model, extra), linear)
    @kernel other(x::Float64) = begin
        v::Float64 = 1 + x
    end
    @test_throws ArgumentError merge(RK.rename(model, :y => :v), other)
    @test_throws ArgumentError merge(RK.record_input(model, :data => (:x,)), linear)
    # So do those of a kernel that `plate_cell` or `plate_partition` derives.
    @kernel cells(x::Float64, v::Vector{Float64}) = begin
        y::Float64 = exp(x)
        p = plate(v) do vi
            vi * y
        end
    end
    @test_throws ArgumentError merge(cells, linear)
    @test_throws ArgumentError merge(plate_cell(cells, :p), linear)
    # The same text means something else in another module.
    @kernel written(x::Float64) = begin
        y::Float64 = scale(x) + 1
    end
    @test_throws ArgumentError merge(written, Other.written)
end

@testset "equal computations, declared alternatives and inputs are not a clash" begin
    @kernel again(x::Float64) = begin
        y::Float64 = exp(x)
        more::Float64 = y + 1
    end
    @test value(merge(model, again), (:total, :more), 0.5) == (2exp(0.5), exp(0.5) + 1)
    @test merge(model, model) isa RK.KernelSpec
    # Written the same, though structural CSE cannot join them.
    @kernel formula_a(x::Float64, xs::Vector{Float64}) = begin
        y::Float64 = exp(x) + 1
        s = plate(xs) do u
            u * x + 1
        end
    end
    @kernel formula_b(x::Float64, xs::Vector{Float64}) = begin
        y::Float64 = exp(x) + 1
        s = plate(xs) do u
            u * x + 1
        end
    end
    @test value(merge(formula_a, formula_b), (:y, :s), 0.5, [1.0, 2.0]) == (exp(0.5) + 1, [1.5, 2.0])
    @kernel formula_c(x::Float64, xs::Vector{Float64}) = begin
        s = plate(xs) do u
            u * x + 2
        end
    end
    @test_throws ArgumentError merge(formula_a, formula_c)
    # Also with a macro call, which carries the line it was written on.
    @kernel dotted_a(x::Float64, xs::Vector{Float64}, w::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) + x
        s = plate(xs) do u
            sum(@. u * w + 1)
        end
    end
    @kernel dotted_b(x::Float64, xs::Vector{Float64}, w::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) + x
        s = plate(xs) do u
            sum(@. u * w + 1)
        end
    end
    @test value(merge(dotted_a, dotted_b), (:y, :s), 0.5, [1.0, 2.0], [1.0, 2.0]) ==
        (exp.([1.0, 2.0]) .+ 0.5, [5.0, 8.0])
    @kernel dotted_c(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) - x
    end
    text = message(() -> merge(dotted_a, dotted_c))
    # A statement written with `@.` is recorded with its dots written out (0.2.343),
    # so the message quotes that form. It has no macro call, and so no place.
    @test occursin("exp.(xs) .+ x", text) && occursin("exp.(xs) .- x", text) && !occursin("#=", text)
    @test !occursin("(+).", text) && !occursin("three operands", text)
    # `@.` writes `exp(xs) + x` as `(+).(exp.(xs), x)`; by hand it is
    # `exp.(xs) .+ x`. Julia lowers both to the same code, so they are one statement.
    @kernel two_macro(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) + x
    end
    @kernel two_hand(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = exp.(xs) .+ x
    end
    @test value(merge(two_macro, two_hand), :y, 0.5, [1.0, 2.0]) == exp.([1.0, 2.0]) .+ 0.5
    @test value(merge(two_hand, two_macro), :y, 0.5, [1.0, 2.0]) == exp.([1.0, 2.0]) .+ 0.5
    # With three operands `@.` writes one call of `+` and the hand spelling two.
    # The refusal shows them as recorded, so that the reader sees what differs.
    @kernel three_macro(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) + x + 1
    end
    @kernel three_hand(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = exp.(xs) .+ x .+ 1
    end
    text = message(() -> merge(three_macro, three_hand))
    @test occursin("`y` is `(+).(exp.(xs), x, 1)` in the first kernel", text)
    @test occursin("`(exp.(xs) .+ x) .+ 1` in the second", text)
    @test occursin("one call of `+` with three operands", text)
    @test merge(three_macro, three_macro) isa RK.KernelSpec
    # Inside the call with three operands, a call with two reads as written by
    # hand in both kernels, so that only the three operands stand out.
    @kernel mixed_macro(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = @. exp(xs) * x + x + 1
    end
    @kernel mixed_hand(x::Float64, xs::Vector{Float64}) = begin
        y::Vector{Float64} = exp.(xs) .* x .+ x .+ 1
    end
    text = message(() -> merge(mixed_macro, mixed_hand))
    @test occursin("three operands", text) && !occursin("(*).", text)
    # Two operands in the two spellings are one statement. These two are refused
    # for another reason: `scale` is another function in each module. The refusal
    # then shows one text for both, as for two statements written by hand, and
    # does not give three operands as the reason.
    @kernel module_hand(xs::Vector{Float64}) = begin
        y::Vector{Float64} = scale.(xs) .+ 1
    end
    text = message(() -> merge(Other.dotted_macro, module_hand))
    @test occursin("`y` is `scale.(xs) .+ 1` in the first kernel", text)
    @test !occursin("three operands", text) && !occursin("(+).", text)
    @kernel cheaper(x::Float64) = begin
        @recipe (cost = 0.25) y::Float64 = exp(x)
    end
    @test plan(merge(model, cheaper)).cost < plan(model).cost
    @kernel bare(x::Float64) = begin
        @recipe y::Float64 = 1 + x - 1 + exp(x) - x
    end
    @test merge(model, bare) isa RK.KernelSpec
    # `y` is an input of one of them.
    @kernel reads(y::Float64) = begin
        shifted::Float64 = y + 1
    end
    @test value(merge(model, reads), :shifted, 0.5) == exp(0.5) + 1
    @kernel aliased(z::Float64) = begin
        y::Float64 = z
    end
    @kernel computed(x::Float64) = begin
        z::Float64 = exp(x)
        y::Float64 = z
    end
    @test value(merge(computed, aliased), :y, 0.5) == exp(0.5)
end

# A call may have a method for each type, so `1` and `1.0` are two definitions (row 14mbrtt).
typed(u, ::Int) = u
typed(u, ::Float64) = 2u
@testset "definitions that differ in the type of a written number are two" begin
    @kernel by_int(x::Float64, xs::Vector{Float64}) = begin
        y::Float64 = exp(x) + 1
        s = plate(xs) do u
            typed(u, 1) * x
        end
    end
    @kernel by_float(x::Float64, xs::Vector{Float64}) = begin
        s = plate(xs) do u
            typed(u, 1.0) * x
        end
    end
    @kernel by_float_again(x::Float64, xs::Vector{Float64}) = begin
        s = plate(xs) do u
            typed(u, 1.0) * x
        end
    end
    args = (0.5, [1.0, 2.0])
    @test value(by_int, :s, args...) == [0.5, 1.0] && value(by_float, :s, args...) == [1.0, 2.0]
    @test_throws ArgumentError merge(by_int, by_float)
    @test_throws ArgumentError merge(by_float, by_int)
    @test value(merge(by_float, by_float_again), :s, args...) == [1.0, 2.0]
    @test value(merge(by_int, by_float; replace = (:s,)), (:y, :s), args...) == (exp(0.5) + 1, [1.0, 2.0])
    @kernel plain_int(x::Float64) = begin
        y::Float64 = typed(x, 1)
    end
    @kernel plain_float(x::Float64) = begin
        y::Float64 = typed(x, 1.0)
    end
    text = message(() -> merge(plain_int, plain_float))
    @test occursin("`y` is `typed(x, 1)` in the first kernel and `typed(x, 1.0)` in the second", text)
    # Also inside a value that the source holds itself.
    held(n) = @eval @kernel $(gensym(:held))(x::Float64) = begin
        y::Float64 = typed(x, only(only($((Any[n],)))))
    end
    of_int, of_float, of_float_again = held(1), held(1.0), held(1.0)
    held_value(k) = Base.invokelatest(value, k, :y, 3.0)
    @test held_value(of_int) == 3.0 && held_value(of_float) == 6.0
    @test_throws ArgumentError merge(of_int, of_float)
    @test held_value(merge(of_float, of_float_again)) == 6.0
    same = RK._kernel_same_source
    for (a, b) in ((1, 1.0), (0.5, 0.5f0), (true, 1), (0.0, -0.0), (Any[1], Any[1.0]), ([1], [1.0]),
                   ((Any[1],), (Any[1.0],)), ((; n = Any[1]), (; n = Any[1.0])), (Any[(1, 2)], Any[(1, 2.0)]),
                   (Any[QuoteNode(1)], Any[QuoteNode(1.0)]), ([1 2], [1; 2;;]))
        @test same(:(y = f(x, $a)), :(y = f(x, $a))) && !same(:(y = f(x, $a)), :(y = f(x, $b)))
        @test same(a, a) && !same(a, b)
    end
    # What a source holds itself is the same as a copy of it.
    for a in ([1.0, NaN], Any[1, "a"], big"1.5", (1, [2.0]), (; n = Any[1], m = [1 2; 3 4]), Any[(1, Any[:x])], Dict(:a => [1]))
        @test same(:(y = f(x, $a)), :(y = f(x, $(deepcopy(a)))))
    end
    @test !same(Dict{Symbol,Any}(:n => 1), Dict{Symbol,Any}(:n => 1.0))
end

# A callable can occur anywhere in the expression, including as an argument
# to another function. It need not be a subtype of Function.
struct Shift
    by::Int
end
(s::Shift)(x) = x + s.by
const shift_comparisons = Ref(0)
Base.:(==)(::Shift, ::Shift) = (shift_comparisons[] += 1; true)
Base.hash(::Shift, h::UInt) = hash(Shift, h)

@testset "a callable held by the source must be the same object" begin
    up, down = Shift(1), Shift(-1)
    held(expr) = KernelSpec(:(held(x::Float64) = begin
        y::Float64 = $expr
    end); mod = @__MODULE__)
    for (expr, first_y, last_y) in ((f -> :($f(x)), 4.0, 2.0),
                                    (f -> :(2 * $f(x)), 8.0, 4.0),
                                    (f -> :(only(map($f, (x,)))), 4.0, 2.0),
                                    (f -> :($(Dict(:f => f))[:f](x)), 4.0, 2.0))
        a, b = held(expr(up)), held(expr(down))
        shift_comparisons[] = 0
        @test_throws "cannot merge kernels that compute one value differently" merge(a, b)
        @test shift_comparisons[] == 0
        @test value(merge(a, a), :y, 3.0) == first_y
        @test value(merge(a, held(expr(up))), :y, 3.0) == first_y
        @test value(merge(a, b; replace = (:y,)), :y, 3.0) == last_y
    end
    @test !RK._kernel_same_source((; a = Any[up]), (; a = Any[down]))
    @test !RK._kernel_same_source(Dict(up => 1), Dict(down => 1))
    data = [1.0]
    add(xs) = held(:(x + only($xs)))
    @test value(merge(add(data), add(copy(data))), :y, 3.0) == 4.0
end

@testset "a dotted call of an operator and the dotted operator are one spelling" begin
    same = RK._kernel_same_source
    @test same(:(y = (+).(a, (*).(b, c))), :(y = a .+ b .* c))
    @test same(:(y = (^).(x, 2)), :(y = x .^ 2))
    @test same(:(y = (<).(a, b) ? (-).(a, b) : b), :(y = a .< b ? a .- b : b))
    # More operands, a splat, and what a program can tell apart stay two.
    @test !same(:(y = (+).(a, b, c)), :(y = a .+ b .+ c))
    @test !same(:(y = (+).(a, b...)), :(y = a .+ b))
    @test !same(:(y = f(:((+).(a, b)))), :(y = f(:(a .+ b))))
    @test !same(:(y = @fastmath((+).(a, b))), :(y = @fastmath(a .+ b)))
    @test !same(:(y = (+).(a, b)), :(y = a .- b))
    # The reason they are one: Julia lowers both to the same code.
    lowered(ex) = string(Meta.lower(@__MODULE__, ex))
    operators = (:+, :-, :*, :/, :\, :^, :%, :÷, :&, :|, :⊻, :<, :<=, :>, :>=, :(==), :!=,
                 :≈, :∈, :(=>), :|>, :<|, :<<, :>>, :>>>, ://, :⊗, :∘, :(:), :.., :in, :isa)
    spelled = 0
    for op in operators
        dotted = RK._dotted_operator(op, Any[:a, :b])
        dotted === nothing && continue
        spelled += 1
        @test lowered(Expr(:., op, Expr(:tuple, :a, :b))) == lowered(Expr(:call, dotted, :a, :b))
        @test Meta.parse(string("a ", dotted, " b")) == Expr(:call, dotted, :a, :b)
    end
    @test spelled >= 25
    @test RK._dotted_operator(:.., Any[:a, :b]) === nothing
    @test RK._dotted_operator(:in, Any[:a, :b]) === nothing
    # An assignment and a lazy `&&` with a dot are syntax, not calls.
    @test all(op -> RK._dotted_operator(op, Any[:a, :b]) === nothing, (:(=), :+=, :&&, :||, :.))
    @test RK._dotted_operator(:~, Any[:a, :b]) === Symbol(".~")
end

@testset "replace takes the later computation" begin
    for new in (linear, linear_steps)
        for merged in (merge(model, new; replace = (:y,)), compose(model, new; replace = :y),
                       merge(model, new; replace = [:y]))
            @test value(merged, (:y, :total), 0.5) == (1.5, 3.0)
            @test merged.want_names == model.want_names
        end
        @test value(model, :total, 0.5) == 2exp(0.5)
    end
    @test value(merge(linear, model; replace = (:y,)), (:y, :total), 0.5) == (exp(0.5), 2exp(0.5))
    @kernel cubic(x::Float64) = begin
        y::Float64 = x^3
    end
    @test value(compose(model, linear, cubic; replace = (:y,)), :total, 0.5) == 2 * 0.5^3
    # Replaced twice, once in each merge.
    @test value(merge(merge(model, linear; replace = :y), cubic; replace = :y), :total, 0.5) == 2 * 0.5^3
    # The replaced computation is gone from the graph.
    @test !any(r -> r.op === exp, kernel_graph(merge(model, linear; replace = :y)).recipes)
    @test occursin("only the first kernel computes it", message(() -> merge(model, linear; replace = :total)))
    @test occursin("none of the merged kernels", message(() -> merge(model, linear; replace = :x)))
    @test occursin("none of the merged kernels", message(() -> merge(model, linear; replace = :nope)))
end

increment(x) = x + 1

@testset "replace keeps the conversion of a shared call" begin
    @kernel by_local(x) = begin
        mu::Float64 = increment(x)
        t = 2mu
    end
    @kernel by_recipe(x, mu::Float64) = begin
        @recipe mu::Float64 = increment(x)
        t = 2mu
    end
    @kernel other(x) = begin
        b::Float64 = increment(x)
        raw = increment(x)
        q = 3b
    end
    @kernel replacement(x) = begin
        mu::Float64 = 10x
    end
    for original in (by_local, by_recipe)
        k = merge(merge(original, other), replacement; replace = :mu)
        @test value(k, (:b, :raw, :q, :t), 1; have = :x) === (2.0, 2, 6.0, 20.0)
    end

    # An untyped recipe for a declared input still checks the result.
    @kernel checked(x, mu::Float64) = begin
        @recipe mu = increment(x)
        t = 2mu
    end
    second = RK.rename(checked, :mu => :c, :t => :u)
    for shared in (merge(checked, second), compose(by_recipe, other, second))
        k = merge(shared, replacement; replace = :mu)
        @test value(k, :u, 1.0; have = :x) === 4.0
        @test_throws MethodError value(k, :u, 1; have = :x)
    end
end

@testset "replace follows assignments in their direction" begin
    @kernel forward(x::Float64) = begin
        y::Float64 = exp(x)
        z::Float64 = y
        w::Float64 = z + 1
    end
    @test value(merge(forward, linear; replace = :y), (:z, :w), 0.5) == (1.5, 2.5)
    @kernel backward(x::Float64) = begin
        z::Float64 = exp(x)
        y::Float64 = z
        total::Float64 = 2y
        w::Float64 = z + 1
    end
    @test value(merge(backward, linear; replace = :y), (:y, :z, :total, :w), 0.5) ==
          (1.5, exp(0.5), 3.0, exp(0.5) + 1)
end

@testset "replace leaves a called kernel's own values alone" begin
    @kernel step(a::Float64) = begin
        r::Float64 = exp(a)
        d::Float64 = r + 1
        return r, d
    end
    @kernel shift(r::Float64) = r + 1
    @kernel twice(u::Float64) = 2u
    @kernel parent(x::Float64) = begin
        (y::Float64, e::Float64) = step(x)
        total::Float64 = twice(y)
        s::Float64 = shift(y)
    end
    # `e` is derived inside the call from the call's own result.
    @test value(merge(parent, linear; replace = :y), (:y, :e, :total, :s), 0.5) ==
          (1.5, exp(0.5) + 1, 3.0, 2.5)
    # Two equal calls are joined. Only one of the two names is replaced, and so
    # are only the calls that read it.
    @kernel single(a::Float64) = exp(a)
    @kernel joined(x::Float64) = begin
        y::Float64 = single(x)
        b::Float64 = single(x)
        c::Float64 = twice(y)
        d::Float64 = twice(b)
        f::Float64 = twice(d)
        g::Float64 = twice(c)
    end
    @test value(joined, (:c, :d, :f, :g), 0.5) == (2exp(0.5), 2exp(0.5), 4exp(0.5), 4exp(0.5))
    replaced = merge(joined, linear; replace = :y)
    @test value(replaced, (:y, :b, :c, :d, :f, :g), 0.5) ==
          (1.5, exp(0.5), 3.0, 2exp(0.5), 4exp(0.5), 6.0)
    @kernel other_b(x::Float64) = begin
        b::Float64 = x - 1
    end
    @test value(merge(joined, other_b; replace = :b), (:y, :b, :c, :d, :f, :g), 0.5) ==
          (exp(0.5), -0.5, 2exp(0.5), -1.0, -2.0, 4exp(0.5))
    # The same through a kernel that was itself merged, and called again.
    wrapped = merge(joined, @kernel(begin
        x::Float64
        extra::Float64 = x + 10
    end))
    @test value(merge(wrapped, linear; replace = :y), (:c, :d, :extra), 0.5) == (3.0, 2exp(0.5), 10.5)
    @kernel outer(x::Float64) = begin
        (y::Float64, k::Float64, l::Float64) = pair(x)
        t::Float64 = twice(y)
    end
    @test value(merge(outer, linear; replace = :y), (:k, :l, :t), 0.5) == (2exp(0.5), exp(0.5), 3.0)
end

@testset "replace drops the old value's inverse and keeps its readers'" begin
    @kernel logs(x::Float64) = begin
        y::Float64 = log(x)
        z::Float64 = exp(y)
        t = (y, x)
    end
    @kernel shifted(x::Float64) = begin
        y::Float64 = x + 100
    end
    merged = merge(logs, shifted; replace = :y)
    @test value(merged, (:y, :z), 2.0) == (102.0, exp(102.0))
    # `x = exp(y)` undid `y = log(x)`, which no longer holds.
    @test value(logs, :x, 0.3; have = :y) == exp(0.3)
    @test_throws Exception value(merged, :x, 0.3; have = :y)
    # `y = log(z)` undoes `z = exp(y)`, which still does.
    @test value(merged, :y, exp(3.0); have = :z) == 3.0
end

@testset "replace keeps the argument checks of the calls that remain" begin
    @kernel strict(v::Int) = v + 1
    @kernel guarded(x) = begin
        y = strict(x)
        z = strict(y)
    end
    @kernel plain(x) = begin
        y = 2x
    end
    merged = merge(guarded, plain; replace = :y)
    @test value(merged, :z, 3) == 7
    @test_throws Exception value(merged, :z, 3.5)
    @test value(merged, :y, 3.5) == 7.0
end

# An object keeps one assembled kernel and hands out copies of its graph; a copy
# keeps the record of what each statement assigned.
@kernel object(x::Float64) = begin
    y::Float64 = exp(x)
    scaled(a::Float64)::Float64 = a * y
end
@testset "a kernel taken from an object" begin
    for _ in 1:2    # built, then taken from the kept one
        taken = extract(object; want = :y)
        @test occursin("`y` is `exp(x)` in the first kernel and `1 + x` in the second",
                       message(() -> merge(taken, linear)))
        @test value(merge(taken, linear; replace = :y), :y, 0.5) == 1.5
        @test value(taken, :y, 0.5) == exp(0.5)
    end
end

end
