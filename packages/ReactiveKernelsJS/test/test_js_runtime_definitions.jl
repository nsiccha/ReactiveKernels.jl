module TestJSRuntimeDefinitions

# `js_source` of kernels built from an expression, `KernelSpec(expr; mod)` and
# `kernel_from_expr`. They are built without Julia's closure lowering: a function
# inside a step is a source record that holds what it captures, where the same step
# of a `@kernel` has a closure. Both modules are run in Node against native Julia.

using ReactiveKernels
using ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing

module Home
using ReactiveKernels
shift(x) = x + 1
end

const HAVE = (:o, :w, :a)
const TYPES = (; o = Vector{Int}, w = Vector{Float64}, a = Float64)
# The last one has nothing to iterate over, where some forms raise an error.
const INPUTS = [([1, 2, 3], [0.5, -2.0, 4.0], 0.25), ([4, 5], [1.0, 2.0, 0.75, -3.0], -1.25),
                (Int[], Float64[], 0.75)]

# The prefix keeps a form's name, such as `any`, from hiding the function in `Home`.
definition(name, body) = :($(Symbol(:form_, name))(o::Vector{Int}, w::Vector{Float64}, a::Float64) = begin
    y = $body
    return y
end)

source(kernel) = js_source(kernel; have = HAVE, want = :y, types = TYPES, name = :f)

agree(x::AbstractArray, y) = y isa AbstractArray && size(x) == size(y) && all(map(agree, x, y))
agree(x, y) = x === y || isapprox(x, y; rtol = 1e-12)

# Tests the module of `kernel` in Node against the native kernel.
function test_values(kernel)
    code = source(kernel)
    NODE || return @test_skip "Node.js unavailable"
    native = prepare(kernel; have = HAVE, want = :y)
    for (input, outcome) in zip(INPUTS, js_run(code, :f, INPUTS))
        expected = try
            Some(Base.invokelatest(native, map(copy, input)...))
        catch
            nothing
        end
        @test !outcome.inputs_mutated
        @test (outcome.error === nothing) == (expected !== nothing)
        expected === nothing || outcome.error === nothing &&
            @test agree(something(expected), outcome.value)
    end
end

const FORMS = [
    # Comprehensions and generators.
    :number => :([a * x for x in w]),
    :vector => :([w[i] * a for i in eachindex(w)]),
    :several => :([a * x + length(o) for x in w]),
    :nested => :([a * x + sum([a * v for v in w]) for x in w]),
    :kept => :([a * x for x in w if x > a]),
    :total => :(sum(a * x for x in w)),
    :total_from => :(sum(a * x for x in w if x > 0; init = 1.0)),
    :largest => :(maximum(a * x for x in w)),
    :collected => :(collect(a * x for x in w)),
    :rows => :([[x, a] for x in w]),
    :arms => :(a > 0 ? [a * x for x in w] : [x for x in w]),
    :outside => :([w[i] * a for i in 1:4]),
    # What a step computes first and its functions then read.
    :local_number => :(begin b = sum(w; init = 0.0) + a; [b * x + b for x in w] end),
    :local_vector => :(begin v = a .* w; [v[i] + v[1] for i in eachindex(w)] end),
    :local_tuple => :(begin t = (; p = a, q = w); [t.p * t.q[i] for i in eachindex(w)] end),
    :local_function => :(begin f = x -> a * x; g = v -> f(v) + a; [g(x) for x in w] end),
    :hidden => :([let a = x; a + 1.0 end + a for x in w]),
    # Functions as arguments.
    :mapped => :(map(x -> a * x, w)),
    :do_block => :(map(w) do x; a * x end),
    :dotted => :((x -> a * x).(w)),
    :summed => :(sum(x -> a * x, w)),
    :any => :(any(x -> x > a, w)),
    :all => :(all(x -> x > a, w)),
    :count => :(count(x -> x > a, w)),
    :first => :(findfirst(x -> x > a, w)),
    :filtered => :(filter(x -> x > a, w)),
    :called => :((x -> a * x)(2.0)),
    # The argument's type is part of the function.
    :typed => :(map((x::Float64) -> a * x, w)),
    :typed_plain => :(map((x::Float64) -> 2x, w)),
    :typed_sum => :(sum((x::Float64) -> a * x, w)),
    :typed_called => :(((x::Float64) -> a * x)(2.0)),
    :global_function => :([shift(x) + a for x in w])]

@testset "a function that captures values: $name" for (name, body) in FORMS
    def = definition(name, body)
    test_values(Core.eval(Home, :(@kernel $def)))
    test_values(KernelSpec(def; mod = Home))
end

# `recorded` is a global of no module here; `shift` is one of `Home`, which the
# binding hides.
const BINDINGS = (; scale = 3.0, weights = [2.0, 5.0], recorded = abs2, shift = abs, T = Float64,
    child = prepare(KernelSpec(:(child(x::Float64, s::Float64) = begin r = x * s + 1.0; return r end); mod = Home)))
@testset "a function that captures `bindings`: $name" for (name, body) in [
        :number => :([scale * x + a for x in w]),
        :vector => :([weights[1] * x + weights[2] for x in w]),
        :function => :([recorded(x) + a for x in w]),
        :hides_global => :([shift(x) + a for x in w]),
        :type => :([T(i) * a for i in o]),
        :kernel => :([child(x, a) for x in w])]
    test_values(KernelSpec(definition(name, body); mod = Home, bindings = BINDINGS))
end

# A constant of the module of a `@kernel` and a bound vector are data, which the exported
# module holds: every function that reads their entries has a translation, and their length
# adds no code.
const DATA_FORMS = [
    # Comprehensions and `map`.
    :iterated => :([a * x for x in weights]),
    :indexed => :([weights[i] * a for i in 1:length(weights)]),
    :mapped => :(map(x -> a * x, weights)),
    :captured => :([a * sum(weights .* x) for x in w]),
    :selected => :([a * x for x in weights if x > a]),
    # Reductions of a generator. Julia raises an error for some without entries.
    :summed => :(sum(a * x for x in weights)),
    :started => :(sum(2x for x in weights; init = 0.5)),
    :kept => :(sum(x for x in weights if x > 0.3)),
    :largest => :(maximum(a * x for x in weights)),
    :integers => :(sum(k * a for k in counts; init = 0.0)),
    :nested => :([sum(x * v for x in weights; init = 0.0) for v in w]),
    :vectors => :(sum(sum(r) for r in rows; init = 0.0)),
    # Reductions with a function.
    :sum_of => :(sum(x -> a * x, weights)),
    :squares => :(sum(abs2, weights)),
    :minimum_of => :(minimum(x -> a * x, weights)),
    :lengths => :(sum(length, rows)),
    # Counts, searches and selections.
    :count_of => :(count(x -> x > a, weights)),
    :flags => :(count(flags)),
    :any_of => :(any(x -> x > a, weights)),
    :all_of => :(all(>(0.3), weights)),
    :last_of => :(something(findlast(x -> x > a, weights), 0)),
    :first_flag => :(something(findfirst(flags), 0)),
    :filtered => :(filter(x -> x > a, weights)),
    :position => :(argmax(weights)),
    :none => :(isempty(x for x in weights if x > a))]
vectors(n) = (; weights = Float64[isodd(i) ? i / 4 : -i / 8 for i in 1:n], counts = collect(1:n),
              flags = Bool[i % 3 == 0 for i in 1:n], rows = [Float64[i, i / 2] for i in 1:n])
# The module of a `@kernel` whose constants are vectors of `n` entries.
const CONSTANTS = map((0, 3, 300)) do n
    home = Module(Symbol(:Constants, n))
    Core.eval(home, :(using ReactiveKernels))
    foreach(((k, v),) -> Core.eval(home, :(const $k = $v)), pairs(vectors(n)))
    home
end
without_data(code) = filter(line -> !isempty(line) && !startswith(line, r"const _rk_(bound|const)_"), split(string(code), '\n'))

@testset "a constant or bound vector of any length gives one source: $name" for (name, body) in DATA_FORMS
    def = definition(name, body)
    for kernels in (map(n -> KernelSpec(def; mod = Home, bindings = vectors(n)), (0, 3, 300)),
                    map(home -> Core.eval(home, :(@kernel $def)), CONSTANTS))
        foreach(test_values, kernels)
        @test allequal(map(without_data ∘ source, kernels))
    end
end

@testset "kernel_from_expr, over another step and in a plate" begin
    test_values(kernel_from_expr(:(chained(o::Vector{Int}, w::Vector{Float64}, a::Float64) = begin
        z = a .* w
        y = [a * v + length(z) for v in z]
        return y
    end); mod = Home))
    test_values(KernelSpec(:(cells(o::Vector{Int}, w::Vector{Float64}, a::Float64) = begin
        y = plate(w, Ref(o), Ref(a)) do x, k, s
            sum(s * x * j for j in k; init = 0.0)
        end
        return y
    end); mod = Home))
end

# As in a `@kernel`, a function of another argument type has no translation.
@testset "an argument of another type is refused" begin
    def = definition(:mistyped, :(map((x::Int) -> a * x, w)))
    @test_throws JSEmissionError source(Core.eval(Home, :(@kernel $def)))
    @test_throws JSEmissionError source(KernelSpec(def; mod = Home))
end

end
