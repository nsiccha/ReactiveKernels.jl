module RuntimeHelperExportTests
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
import ReactiveKernelsJS
using DifferentiationInterface: AutoEnzyme
import Enzyme, Statistics
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

function totals(shift)
    @kernel shifted(offset::Float64, xs::Vector{Float64}) = begin
        ys = shift(xs; offset)
        total = sum(ys)
        return total
    end
end

function centered(center)
    @kernel absolute_total(xs::Vector{Float64}) = begin
        total = center(xs)
        return total
    end
end

function programs()
    shift = compile_helper(:(function shift(x; offset) return leaf(x) .+ offset end);
                           mod = @__MODULE__, bindings = (; leaf = identity))
    center = compile_helper(:(function center(x) let f = bound; sum(v -> f(v), x) end end);
                            mod = @__MODULE__, bindings = (; bound = abs))
    totals(shift), centered(center)
end

reference(offset, xs) = sum(xs .+ offset)
const CASES = [(1.0, [-2.0, 3.0]), (-2.0, Float64[]), (0.25, collect(-15.0:15.0))]

@testset "strict preparation and reverse with bound modules and types" begin
    strict = (; type_stability = :error, type_stability_level = :all)
    xs = [1., 3., 5.]
    for (def, bindings, reference) in (
            (:(center(x) = scope.mean(x)), (; scope = Statistics), Statistics.mean),
            (:(center(x) = T(first(x))), (; T = Float64), first))
        helper = compile_helper(def; mod = @__MODULE__, bindings)
        @test (@inferred helper(xs)) === reference(xs)
        kernel = prepare(centered(helper); strict...)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        ad = prepare_ad(kernel, backend, xs; active = :xs, strict...)
        for x in (xs, collect(-7.:9.))
            @test (@inferred kernel(x)) === reference(x)
            value, gradient = ad_value_and_gradient(ad, x)
            @test value == reference(x)
            @test gradient ≈ only(Enzyme.gradient(Enzyme.Reverse, reference, x))
        end
    end
end

@testset "runtime helpers in prepared kernels" begin
    shifted, absolute = programs()
    f = prepare(shifted; type_stability = :error, type_stability_level = :all)
    g = prepare(absolute; type_stability = :error, type_stability_level = :all)
    for (offset, xs) in CASES
        @test (@inferred f(offset, xs)) ≈ reference(offset, xs)
        @test only(Enzyme.gradient(Enzyme.Reverse, t -> f(t, xs), offset)) ≈ length(xs)
    end
    xs = [-2.0, 3.0]
    @test (@inferred g(xs)) == 5.0
    @test only(Enzyme.gradient(Enzyme.Reverse, g, xs)) == sign.(xs)
    @test map(g, [xs, [-1.0]]) == [5.0, 1.0]
end

# A helper that calls another helper, and a kernel with a default and a keyword
# called both with and without them. The helpers hold the kernel prepared.
function nested_totals()
    weighted = KernelSpec(:(weighted(x::Vector{Float64}, s::Float64 = 3.0; t::Float64 = s) = begin
        out = x .* s .+ t
        return out
    end); mod = @__MODULE__)
    inner = compile_helper(:(inner(x) = weighted(x) .+ 0.5); mod = @__MODULE__,
                           bindings = (; weighted))
    outer = compile_helper(:(outer(x, a) = inner(x .* a) .+ weighted(x, a)); mod = @__MODULE__,
                           bindings = (; inner, weighted))
    KernelSpec(:(nested(a::Float64, xs::Vector{Float64}) = begin
        ys = outer(xs, a)
        total = sum(ys)
        return total
    end); mod = @__MODULE__, bindings = (; outer))
end
nested_reference(a, xs) = sum(4 .* a .* xs .+ 3.5 .+ a)

@testset "nested helpers and their kernels in every exporter" begin
    spec = nested_totals()
    f = prepare(spec; type_stability = :error, type_stability_level = :all)
    for (a, xs) in CASES
        @test (@inferred f(a, xs)) ≈ nested_reference(a, xs)
        @test only(Enzyme.gradient(Enzyme.Reverse, t -> f(t, xs), a)) ≈ sum(4 .* xs .+ 1)
    end
    jax = jax_source(spec; have = (:a, :xs), want = :total)
    if rk_jax_available()
        for (a, xs) in CASES
            result = rk_jax_evaluate(jax, :kernel, (a, xs); grad = true)
            @test result.value ≈ nested_reference(a, xs)
            @test only(result.grad) ≈ sum(4 .* xs .+ 1)
        end
    else
        @test occursin("jnp.sum", string(jax))
        @test_skip "RK_JAX_PYTHON is not configured"
    end
    cpp = cpp_source(spec; have = (:a, :xs), want = :total, runtime = :portable,
                     name = :nested_total)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            file, lib = joinpath(dir, "nested.cpp"), joinpath(dir, "nested." * Libdl.dlext)
            write(file, cpp)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
            Libdl.dlopen(lib) do handle
                output = Ref(0.0)
                for (a, xs) in CASES
                    @test ccall(Libdl.dlsym(handle, :nested_total), Cint,
                                (Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                a, xs, length(xs), output) == 0
                    @test output[] ≈ nested_reference(a, xs)
                end
            end
        end
    end
    js = ReactiveKernels.js_source(spec; have = (:a, :xs), want = :total,
        types = (; a = Float64, xs = Vector{Float64}), name = :nested_total)
    if Sys.which("node") === nothing
        @test_skip "Node unavailable"
    else
        for (result, (a, xs)) in zip(ReactiveKernels.js_run(js, :nested_total, CASES), CASES)
            @test result.error === nothing
            @test result.value ≈ nested_reference(a, xs)
        end
    end
end

@testset "the same runtime helper source in JAX" begin
    shifted, absolute = programs()
    source = jax_source(shifted; have = (:offset, :xs), want = :total)
    callback = jax_source(absolute; have = :xs, want = :total)
    average = compile_helper(:(avg(x) = T(scope.mean(x))); mod = @__MODULE__,
                             bindings = (; scope = Statistics, T = Float64))
    bound = jax_source(centered(average); have = :xs, want = :total)
    @test occursin("jnp.sum", string(source))
    @test occursin("jnp.sum", string(callback))
    @test !occursin("<function ", string(callback))
    if rk_jax_available()
        for (offset, xs) in CASES
            result = rk_jax_evaluate(source, :kernel, (offset, xs); grad = true)
            @test result.value ≈ reference(offset, xs)
            @test only(result.grad) ≈ length(xs)
        end
        xs = [-2.0, 3.0]
        result = rk_jax_evaluate(callback, :kernel, (xs,); grad = true)
        @test result.value == sum(abs, xs)
        @test result.grad ≈ sign.(xs)
        result = rk_jax_evaluate(bound, :kernel, (xs,); grad = true)
        @test result.value == Statistics.mean(xs)
        @test result.grad ≈ fill(inv(length(xs)), length(xs))
    else
        @test_skip "RK_JAX_PYTHON is not configured"
    end
end

# A definition as `@traceable` records it, beside the one `compile_helper` builds.
module RecordedHelpers
using ReactiveKernels, ReactiveKernelsCpp
@traceable column_count(X) = size(X, 2)
end
import .RecordedHelpers: column_count
function recorded_and_compiled(def; bindings = (;))
    Core.eval(RecordedHelpers, :(@traceable $def))
    recorded = Base.invokelatest(getglobal, RecordedHelpers, def.args[1].args[1])
    recorded, compile_helper(def; mod = @__MODULE__, bindings)
end

# A type with a recorded `size` of its own, as any package may have one. It says nothing
# about the `size` of a `Matrix`, so the exports below are as they are without it.
struct LeftHalf <: AbstractMatrix{Float64}
    values::Matrix{Float64}
end
@traceable Base.size(A::LeftHalf) = (size(A.values, 1), size(A.values, 2) ÷ 2)

copy_rows_definition(name, width) = :(function $name(X)
    N = size(X, 1); d = $width
    OUT = zeros(N, d)
    for b in 1:N
        q = zeros(d)
        for i in 1:d
            q[i] = X[b, i]
        end
        for i in 1:d
            OUT[b, i] = q[i]
        end
    end
    OUT
end)
# The width from Julia's `size`, and from a function with a recorded source.
const COPY_ROWS = (copy_rows_definition(:copy_rows, :(size(X, 2))),
                   copy_rows_definition(:copy_counted_rows, :(column_count(X))))

# Which arrays a function allocated itself is a fact about its body, which a
# compiled helper holds one call further in than a recorded one.
@testset "a compiled helper's array copies are blocks, as a recorded one's are" for definition in COPY_ROWS
    recorded, compiled = map(recorded_and_compiled(definition)) do copy_rows
        spec = KernelSpec(:(copied(X::Matrix{Float64}) = begin
            out = copy_rows(X)
            total = sum(abs2, out)
            return total
        end); mod = @__MODULE__, bindings = (; copy_rows))
        jax_source(spec; have = :X, want = :total)
    end
    # No copy writes one element per step; how the rows' own loop runs is not
    # this test's subject.
    for source in (recorded, compiled)
        @test !occursin(r"\.at\[\w+ - 1\]\.set\(", string(source))
        @test !occursin(r"\.at\[\w+ - 1, \w+ - 1\]\.set\(", string(source))
    end
    loops(source) = count("jax.lax.fori_loop(", string(source))
    @test loops(compiled) == loops(recorded) <= 1
    if rk_jax_available()
        for X in ([1.0 4.0 7.0; 0.5 2.0 -0.5], reshape(collect(1.0:5.0), 5, 1), zeros(0, 2), zeros(2, 0))
            result = rk_jax_evaluate(compiled, :kernel, (X,); grad = true)
            @test result.value ≈ sum(abs2, X)
            # Python returns a matrix as its rows.
            @test Float64[g for row in result.grad for g in row] ≈ vec(permutedims(2 .* X))
        end
    else
        @test_skip "RK_JAX_PYTHON is not configured"
    end
end

const BUMP = :(function bump(w, x)
    for s in eachindex(w)
        w[s] += x * s
    end
    return x
end)
# Writes its argument, then gives the name a new array, which its caller never sees.
const SHIFT = :(function shift(w, x = 2.0; c = 1.0)
    for s in eachindex(w)
        w[s] += c * x
    end
    w = 2 .* w
    return sum(w)
end)
# The caller reads the array after a call, a loop of calls, a branch, a loop of
# calls that pass the array on, and calls with and without defaults.
const BUMP_CALLERS = [
    :(function caller(x, w0); w = copy(w0); t = bump(w, x); t + sum(abs2, w); end),
    :(function caller(x, w0)
        w = copy(w0); t = 0.0
        for k in 1:3; t += bump(w, x); end
        t + sum(abs2, w)
    end),
    :(function caller(x, w0)
        w = copy(w0); t = 0.0
        if x > 1; t += bump(w, x); end
        t + sum(abs2, w)
    end),
    :(function caller(x, w0)
        w = copy(w0); t = 0.0
        for k in 1:2; t += pass_on(w, x); end
        t + sum(abs2, w)
    end),
    :(function caller(x, w0)
        w = copy(w0)
        t = shift(w) + shift(w, x) + shift(w, x; c = 3.0)
        t + sum(abs2, w)
    end)]

@testset "a caller sees what a compiled helper writes into its argument" begin
    bump = compile_helper(BUMP; mod = @__MODULE__)
    pass_on = compile_helper(:(pass_on(w, x) = bump(w, x) + bump(w, 2x)); mod = @__MODULE__,
                             bindings = (; bump))
    shift = compile_helper(SHIFT; mod = @__MODULE__)
    for def in BUMP_CALLERS
        caller = compile_helper(def; mod = @__MODULE__, bindings = (; bump, pass_on, shift))
        spec = KernelSpec(:(written(a::Float64, x::Float64, w0::Vector{Float64}) = begin
            value = caller(x, w0)
            total = a * value
            return total
        end); mod = @__MODULE__, bindings = (; caller))
        # `x` is a device input in one module and prepared data in the other.
        device = jax_source(spec; have = (:x, :a, :w0), want = :total)
        host = jax_source(spec; have = (:a, :x, :w0), want = :total, data = (:x, :w0))
        native = prepare(spec; have = (:x, :a, :w0), want = :total)
        if rk_jax_available()
            for (x, w0) in ((1.5, [1.0, -2.0, 0.5]), (0.5, Float64[]))
                result = rk_jax_evaluate(device, :kernel, (x, 2.0, w0); grad = true)
                @test result.value ≈ native(x, 2.0, w0) ≈ 2 * caller(x, w0)
                @test result.grad ≈ Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Active(x), Enzyme.Const(2.0), Enzyme.Const(w0))[1][1]
                @test rk_jax_evaluate(host, :kernel, (2.0, x, w0); prepare = true).value ≈
                      native(x, 2.0, w0)
            end
        else
            @test_skip "RK_JAX_PYTHON is not configured"
        end
    end
end

@testset "a do block exports as the lambda it stands for" begin
    lambda, block = map((:(center(x) = sum(v -> bound(v) + 1, x)),
                         :(center(x) = sum(x) do v; bound(v) + 1; end))) do def
        centered(compile_helper(def; mod = @__MODULE__, bindings = (; bound = abs)))
    end
    have, want = :xs, :total
    @test string(jax_source(block; have, want)) == string(jax_source(lambda; have, want))
    @test cpp_source(block; have, want, runtime = :portable, name = :total) ==
          cpp_source(lambda; have, want, runtime = :portable, name = :total)
    g = prepare(block; type_stability = :error, type_stability_level = :all)
    xs = [-2.0, 3.0]
    @test (@inferred g(xs)) === 7.0
    @test only(Enzyme.gradient(Enzyme.Reverse, g, xs)) == sign.(xs)
end

# Every form with its value as a plain Julia function of the same input.
const LOCAL_FORMS = [
    :(f(x) = sum(map(v -> begin y = v^2; y + 1 end, x))) => x -> sum(v -> v^2 + 1, x),
    :(f(x) = sum(x) do v; y = 2v; y += bound(v); y * y; end) => x -> sum(v -> (2v + abs(v))^2, x),
    :(f(x) = sum(v -> begin y = v; let k = 3.0; y = k * y; end; y end, x)) => x -> sum(v -> 3v, x),
    :(f(x) = sum(map(v -> begin t = sum(w -> begin q = w * v; q end, x); t * v end, x))) =>
        x -> sum(x) * sum(abs2, x),
    :(f(x) = sum(x) do v; if v > 0; y = v else y = -2v end; y; end) =>
        x -> sum(v -> v > 0 ? v : -2v, x),
    :(f(x) = sum(x) do v; (a, b) = (v, 2v); a * b; end) => x -> sum(v -> 2v^2, x),
    :(f(x) = begin s = sum(x); s /= length(x); sum(v -> (d = v - s; d * d), x) end) =>
        x -> sum(v -> (v - sum(x) / length(x))^2, x),
    # The nested `bound` is a local and hides the binding.
    :(f(x) = sum(v -> begin bound = 2v; bound end, x) + bound(sum(x))) =>
        x -> 2sum(x) + abs(sum(x))]
# `cpp_source` has no `map` over two vectors.
const LOCAL_PAIRS =
    :(f(x) = sum(map((a, b) -> begin c = a * b; c + a end, x, 2 .* x))) => x -> sum(v -> 2v^2 + v, x)
const LOCAL_GENERATOR =
    :(f(x) = sum(begin y = 3v; y end for v in x)) => x -> sum(v -> 3v, x)
local_form(def) = centered(compile_helper(def; mod = @__MODULE__, bindings = (; bound = abs)))
local_forms() = [local_form(def) for (def, _) in LOCAL_FORMS]
const LOCAL_INPUTS = ([-2.0, 3.0], [0.5], collect(-3.0:4.0))

@testset "nested functions with their own locals prepare and differentiate" begin
    for (def, reference) in [LOCAL_FORMS; LOCAL_PAIRS; LOCAL_GENERATOR]
        g = prepare(local_form(def); type_stability = :error, type_stability_level = :all)
        for xs in LOCAL_INPUTS
            @test (@inferred g(xs)) ≈ reference(xs)
            @test only(Enzyme.gradient(Enzyme.Reverse, g, xs)) ≈
                  only(Enzyme.gradient(Enzyme.Reverse, reference, xs))
        end
    end
end

@testset "nested functions with their own locals in JAX" begin
    forms = [LOCAL_FORMS; LOCAL_PAIRS]
    sources = [jax_source(local_form(def); have = :xs, want = :total) for (def, _) in forms]
    if rk_jax_available()
        for (source, (_, reference)) in zip(sources, forms), xs in LOCAL_INPUTS
            result = rk_jax_evaluate(source, :kernel, (xs,); grad = true)
            @test result.value ≈ reference(xs)
            @test result.grad ≈ only(Enzyme.gradient(Enzyme.Reverse, reference, xs))
        end
    else
        @test_skip "RK_JAX_PYTHON is not configured"
    end
end

# A helper is built without Julia's closure lowering, so each generator in it holds a
# record of its element and what that reads. The exporters write it as a generator again.
# Each form is beside its value as a plain Julia function of the same input.
const GENERATORS = [
    :element => LOCAL_GENERATOR,
    :capture => :(f(x) = begin s = sum(x); sum([v * s for v in x] .* (1:length(x))) end) =>
        x -> sum(v * sum(x) * i for (i, v) in enumerate(x); init = 0.0),
    :typed => :(f(x) = 1.0 * sum(Float32[v^2 for v in x])) => x -> 1.0 * sum(Float32[v^2 for v in x]),
    :entries => :(f(x) = sum([v for v in x])) => x -> sum(x),
    :binding => :(f(x) = sum(bound(v) for v in x; init = 1.0)) => x -> 1 + sum(abs, x),
    :type => :(f(x) = sum([T(i) for i in 1:length(x)] .* x)) => x -> sum(i * v for (i, v) in enumerate(x); init = 0.0),
    :kept => :(f(x) = sum(v for v in x if bound(v) > 1; init = 0.0)) => x -> sum(v for v in x if abs(v) > 1; init = 0.0),
    :ranges => :(f(x) = sum([v * w + v for v in x, w in 1:3])) => x -> 9sum(x),
    :ranges_kept => :(f(x) = sum(v * w for v in x, w in 1:2 if v > w; init = 0.0)) =>
        x -> sum(v * w for v in x, w in 1:2 if v > w; init = 0.0),
    :nested => :(f(x) = begin a = sum(x); sum(sum(w * v * a for w in x; init = 0.0) for v in x; init = 0.0) end) => x -> sum(x)^3,
    :dotted => :(f(x) = sum([p[1] * p[2] for p in zip(x, 2 .* x)]) + sum(v for v in x .+ 1.0; init = 0.0)) =>
        x -> 2sum(abs2, x) + sum(x) + length(x),
    :in_function => :(f(x) = sum(map(v -> sum(w * v for w in x; init = 0.0), x))) =>
        x -> sum(x) * sum(x),
    # A record numbers its own names, so `s` of both elements and of the helper are
    # spelled alike: they stay three variables.
    :names => :(f(x) = begin
        s = 2.0
        u = sum(let s = v; s * s end for v in x; init = 0.0)
        sum([let r = v; r * s end + s for v in x]) + u * s
    end) => x -> 2sum(x) + 2length(x) + 2sum(abs2, x),
    :hidden => :(f(x) = begin a = sum(x); sum([let a = v; a + 1 end + a for v in x]) end) =>
        x -> sum(v + 1 + sum(x) for v in x; init = 0.0)]
generator_form(def) = centered(compile_helper(def; mod = @__MODULE__, bindings = (; bound = abs, T = Float64)))
const GENERATOR_INPUTS = ([-2.0, 3.0], [0.5], collect(-3.0:4.0), Float64[])
# `nothing` where the form raises an error, as `sum` of an empty generator does.
generator_value(f, xs) = try f(xs) catch; nothing end

@testset "a helper's generator in JAX: $name" for (name, (def, reference)) in GENERATORS
    native = prepare(generator_form(def))
    source = jax_source(generator_form(def); have = :xs, want = :total)
    @test string(source) == string(jax_source(generator_form(def); have = :xs, want = :total))
    if rk_jax_available()
        for xs in GENERATOR_INPUTS
            value = generator_value(reference, xs)
            @test generator_value(native, xs) == value || native(xs) ≈ value
            if value === nothing
                @test_throws Exception rk_jax_evaluate(source, :kernel, (xs,))
            else
                result = rk_jax_evaluate(source, :kernel, (xs,); grad = true)
                @test result.value ≈ value
                isempty(xs) || @test result.grad ≈ only(Enzyme.gradient(Enzyme.Reverse, reference, xs))
            end
        end
    else
        @test_skip "RK_JAX_PYTHON is not configured"
    end
end

# These have a length that depends on the values, which no JAX array has.
const GROWN_GENERATORS = [
    :kept_entries => :(f(x) = sum([v for v in x if bound(v) > 1] .+ 1.0)) => x -> sum(v + 1 for v in x if abs(v) > 1; init = 0.0),
    :kept_typed => :(f(x) = sum(T[v^2 for v in x if v > 0])) => x -> sum(v^2 for v in x if v > 0; init = 0.0),
    :clauses => :(f(x) = sum([v * w for v in x for w in 1:2])) => x -> 3sum(x)]

@testset "a helper's generator in C++" begin
    forms = [GENERATORS; GROWN_GENERATORS]
    sources = [cpp_source(generator_form(def); have = :xs, want = :total, runtime = :portable, name = Symbol(:generator_, name))
               for (name, (def, _)) in forms]
    @test all(zip(sources, forms)) do (source, (name, (def, _)))
        string(source) == string(cpp_source(generator_form(def); have = :xs, want = :total, runtime = :portable, name = Symbol(:generator_, name)))
    end
    for (_, (def, _)) in GROWN_GENERATORS
        @test_throws JAXEmissionError jax_source(generator_form(def); have = :xs, want = :total)
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            file, lib = joinpath(dir, "generators.cpp"), joinpath(dir, "generators." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
            Libdl.dlopen(lib) do handle
                @testset "$name" for (name, (_, reference)) in forms
                    for xs in GENERATOR_INPUTS
                        value, output = generator_value(reference, xs), Ref(0.0)
                        status = ccall(Libdl.dlsym(handle, Symbol(:generator_, name)), Cint,
                                       (Ptr{Cdouble}, Int64, Ref{Cdouble}), xs, length(xs), output)
                        @test (status == 0) == (value !== nothing)
                        value === nothing || @test output[] ≈ value
                    end
                end
            end
        end
    end
end

@testset "nested functions with their own locals in C++" begin
    names = [Symbol(:local_form_, i) for i in eachindex(LOCAL_FORMS)]
    sources = [cpp_source(spec; have = :xs, want = :total, runtime = :portable, name)
               for (spec, name) in zip(local_forms(), names)]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            for (source, name, (_, reference)) in zip(sources, names, LOCAL_FORMS)
                file, lib = joinpath(dir, "$name.cpp"), joinpath(dir, "$name." * Libdl.dlext)
                write(file, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
                Libdl.dlopen(lib) do handle
                    output = Ref(0.0)
                    for xs in LOCAL_INPUTS
                        @test ccall(Libdl.dlsym(handle, name), Cint,
                                    (Ptr{Cdouble}, Int64, Ref{Cdouble}), xs, length(xs), output) == 0
                        @test output[] ≈ reference(xs)
                    end
                end
            end
        end
    end
end

@testset "the same keyword call and callback in portable C++" begin
    shifted, absolute = programs()
    source = cpp_source(shifted; have = (:offset, :xs), want = :total,
                        runtime = :portable, name = :shifted_total)
    callback = cpp_source(absolute; have = :xs, want = :total,
                          runtime = :portable, name = :absolute_total)
    magnitude = compile_helper(:(magnitude(x) = T(scope.abs(sum(x)))); mod = @__MODULE__,
                               bindings = (; scope = Base, T = Float64))
    bound = cpp_source(centered(magnitude); have = :xs, want = :total,
                       runtime = :portable, name = :magnitude)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            file = joinpath(dir, "shifted.cpp")
            lib = joinpath(dir, "shifted." * Libdl.dlext)
            write(file, source, "\n", callback, "\n", bound)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
            Libdl.dlopen(lib) do handle
                fn = Libdl.dlsym(handle, :shifted_total)
                output = Ref(0.0)
                for (offset, xs) in CASES
                    @test ccall(fn, Cint, (Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                offset, xs, length(xs), output) == 0
                    @test output[] ≈ reference(offset, xs)
                    @test ccall(Libdl.dlsym(handle, :magnitude), Cint,
                                (Ptr{Cdouble}, Int64, Ref{Cdouble}), xs, length(xs), output) == 0
                    @test output[] ≈ abs(sum(xs))
                    if !isempty(xs)
                        @test ccall(Libdl.dlsym(handle, :absolute_total), Cint,
                                    (Ptr{Cdouble}, Int64, Ref{Cdouble}), xs, length(xs), output) == 0
                        @test output[] ≈ sum(abs, xs)
                    end
                end
            end
        end
    end
end

@testset "the same keyword call and callback in JavaScript" begin
    shifted, absolute = programs()
    source = ReactiveKernels.js_source(shifted; have = (:offset, :xs), want = :total,
        types = (; offset = Float64, xs = Vector{Float64}), name = :shifted_total)
    callback = ReactiveKernels.js_source(absolute; have = (:xs,), want = :total,
        types = (; xs = Vector{Float64}), name = :absolute_total)
    if Sys.which("node") === nothing
        @test_skip "Node unavailable"
    else
        results = ReactiveKernels.js_run(source, :shifted_total, CASES)
        @test length(results) == length(CASES)
        for (result, args) in zip(results, CASES)
            @test result.error === nothing
            @test result.value ≈ reference(args...)
            @test !result.inputs_mutated
        end
        rows = [(xs,) for (_, xs) in CASES if !isempty(xs)]
        totals = ReactiveKernels.js_run(callback, :absolute_total, rows)
        @test length(totals) == length(rows)
        for (result, (xs,)) in zip(totals, rows)
            @test result.error === nothing
            @test result.value ≈ sum(abs, xs)
            @test !result.inputs_mutated
        end
    end
end
end
