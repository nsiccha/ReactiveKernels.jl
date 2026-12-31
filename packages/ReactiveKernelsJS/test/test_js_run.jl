module TestJSRun

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing
const js_run = ReactiveKernels.js_run

@kernel js_kinds(x::Vector{Float64}, k::Int, flag::Bool) = begin
    n = length(x)
    y = x .* k
    z = !flag
    return y
end

@kernel identities(a, b) = begin
    same = a === b
    different = a !== b
    equal = isequal(a, b)
end
@kernel row_identity(rows, target, weight) = begin
    matches = plate(rows, Ref(target), Ref(weight)) do row, reference, w
        row !== reference ? 0 : w
    end
    total = sum(matches)
end
@kernel literal_identity(x::Float64) = begin
    positive = x === NaN
    negative = x === -NaN
end

# One output, whose type is a whole tuple or named tuple.
@kernel js_named(w::Matrix{Float64}, k::Int) = begin
    twice = k .* w
    return (; twice, above = w .> 1, shape = size(twice), n = k, flat = vec(w))
end
@kernel js_nested(x::Vector{Float64}, m::Matrix{Int}, flag::Bool) = begin
    return (m, (; flags = x .> 0, inner = (length(x), flag, (; m, x))), sum(x))
end
@kernel js_long(k::Int, x::Float64) = begin
    return (; counts = (k, k + 1, k + 2, k + 3), tail = (x, k, k, k, k), one = (k,))
end

# Hand-written modules for the runner's own contract, beside the emitted ones.
const ECHO = """
export class JuliaError extends Error {
  constructor(type, message) { super(message); this.name = type; }
}
export const INPUTS = [{ name: "x", type: "Vector{Float64}" }];
export const OUTPUTS = [{ name: "x", type: "Vector{Float64}" }];
export const RETURNS = "x";
export function echo(x) { return Array.from(x); }
export function kind(x) { return ArrayBuffer.isView(x) ? [1] : [0]; }
export function fail(x) { throw new JuliaError("DomainError", "naïve \\"quoted\\" — 𝑥 = " + x[0]); }
export function bug(x) { return x.nothing.here; }
export function mutate(x) { x[0] = 42; return Array.from(x); }
export function spin(x) { for (;;) {} }
"""

@testset "js_run" begin
    if !NODE
        @test_skip "no node on the PATH"
    else
        @testset "values come back in the native shape and types" begin
            want = (count = :n, scaled = :y, negated = :z)
            source = ReactiveKernels.js_source(js_kinds; have = (:x, :k, :flag), want,
                                               types = (; x = Vector{Float64}, k = Int, flag = Bool),
                                               name = :kinds)
            native = prepare(js_kinds; have = (:x, :k, :flag), want = (:n, :y, :z))
            cases = [(Float64[], 2, true), ([1.5], -3, false), (collect(range(0, 1; length = 1000)), 7, true)]
            for vectors in (:array, :float64array)
                outcomes = js_run(source, :kinds, cases; vectors)
                @test length(outcomes) == length(cases)
                for (c, o) in zip(cases, outcomes)
                    n, y, z = native(c...)
                    @test o.error === nothing && !o.inputs_mutated
                    @test o.value isa NamedTuple{(:count, :scaled, :negated),Tuple{Int64,Vector{Float64},Bool}}
                    @test o.value.count === n && o.value.scaled == y && o.value.negated === z
                end
            end
            # A tuple WANT gives a tuple; a name gives the value.
            tuple = ReactiveKernels.js_source(js_kinds; have = (:x, :k, :flag), want = (:n, :z),
                                              types = (; x = Vector{Float64}, k = Int, flag = Bool))
            @test only(js_run(tuple, :kernel, [([1.0, 2.0], 1, false)])).value === (2, true)
        end

        @testset "every WANT form comes back as native prepare returns it" begin
            have = (:x, :k, :flag)
            types = (; x = Vector{Float64}, k = Int, flag = Bool)
            cases = [(Float64[], 2, true), ([1.5, -2.0], -3, false)]
            for want in (:n, (:n,), (:n, :z), (count = :n, scaled = :y, negated = :z),
                         (a = (:n, :z), b = (c = :y,)), (:n, (s = :y,)), (first = :n, again = :n),
                         (one = :z,), (:y, :n))
                source = ReactiveKernels.js_source(js_kinds; have, want, types)
                native = prepare(js_kinds; have, want)
                for (c, o) in zip(cases, js_run(source, :kernel, cases))
                    expected = native(c...)
                    @test o.error === nothing
                    @test typeof(o.value) == typeof(expected) && isequal(o.value, expected)
                end
            end
        end

        @testset "a returned tuple or named tuple has the native types" begin
            matrices = ([1.0 2.0; 3.0 -0.0], [NaN 1.5], zeros(0, 3), zeros(2, 0), zeros(0, 0))
            cases = ["matrices" => (js_named, [(w, 2) for w in matrices]),
                     "nested" => (js_nested, [(x, Int.(isfinite.(w)), flag) for w in matrices
                                              for (x, flag) in ((Float64[], true), ([1.0, -2.0], false))]),
                     "long" => (js_long, [(3, 0.5), (-1, Inf)])]
            @testset "$name" for (name, (kernel, inputs)) in cases
                source, native = ReactiveKernels.js_source(kernel), prepare(kernel)
                for vectors in (:array, :float64array), (c, o) in zip(inputs, js_run(source, :kernel, inputs; vectors))
                    expected = native(c...)
                    @test o.error === nothing
                    @test typeof(o.value) == typeof(expected) && isequal(o.value, expected)
                end
            end
        end

        @testset "a type `js_run` does not know leaves the whole output untyped" begin
            declared(type, value) = only(js_run("""
                export const INPUTS = [], OUTPUTS = [{ name: "y", type: $(repr(type)) }], RETURNS = "y";
                export function f() { return $value; }
                """, :f, [()])).value
            @test declared("Tuple{Int64, Matrix{Float64}}", "[1, [[2, 3]]]") == (1, [2.0 3.0])
            spaced = NamedTuple{(Symbol("a b"), :end, Symbol("a β")),Tuple{Int64,Bool,Int64}}
            @test declared(string(spaced), "{ \"a b\": 1, end: true, \"a β\": 2 }") === spaced((1, true, 2))
            for type in ("Tuple{Int64, Rational{Int64}}", "Tuple{Int64, Vararg{Int64}}", "Tuple{Int64, Any}")
                @test isequal(declared(type, "[1, 2]"), [1.0, 2.0])
            end
            for type in ("@NamedTuple{a::Int64, b::Rational{Int64}}", "@NamedTuple{a::Int64, b}")
                value = declared(type, "{ a: 1, b: [[2], [3]] }")
                @test value.a === 1.0 && value.b isa Vector{Any} && value.b == [[2.0], [3.0]]
            end
            # A value that is not of its declared type is an error, as for one output.
            @test_throws ReactiveKernels.JSRunError declared("Tuple{Int64, Int64}", "[1]")
            @test_throws ReactiveKernels.JSRunError declared("Tuple{Int64, Int64}", "[1, 2, 3]")
            @test_throws ReactiveKernels.JSRunError declared("@NamedTuple{a::Int64}", "{ b: 1 }")
            @test_throws ReactiveKernels.JSRunError declared("@NamedTuple{a::Int64}", "{ a: 1, b: 2 }")
        end

        @testset "numbers cross exactly, nonfinite ones and -0.0 included" begin
            x = [NaN, Inf, -Inf, -0.0, 0.1, 1e-310, prevfloat(1.0), 2.0^53,
                 -NaN, reinterpret(Float64, 0x7ff8000000000001)]
            o = only(js_run(ECHO, :echo, [(x,)]))
            @test reinterpret(UInt64, o.value) == reinterpret(UInt64, x)
            @test only(js_run(ECHO, :kind, [(x,)]; vectors = :array)).value == [0.0]
            @test only(js_run(ECHO, :kind, [(x,)]; vectors = :float64array)).value == [1.0]
        end

        @testset "identity, copies and shared rows" begin
            p = plan(identities; have = (:a, :b), want = (:same, :different, :equal))
            native = prepare(p)
            for a in (Float64[], [1.0, 2.0], zeros(0, 3), [1.0 2.0; 3.0 4.0])
                source = ReactiveKernels.js_source(p; types = (typeof(a), typeof(a)))
                cases = [(a, a), (a, copy(a))]
                for vectors in (:array, :float64array)
                    for (c, o) in zip(cases, js_run(source, :kernel, cases; vectors))
                        @test o.error === nothing && !o.inputs_mutated
                        @test o.value === native(c...)
                    end
                end
            end
            rows = plan(row_identity; have = (:rows, :target, :weight), want = :total)
            V = Vector{Float64}
            source = ReactiveKernels.js_source(rows; types = (Vector{V}, V, Int))
            a = [1.0]
            cases = [(V[], a, 1), ([a, copy(a), Float64[], a], a, 2), (fill(a, 129), a, -1)]
            reference = prepare(rows)
            for vectors in (:array, :float64array)
                for (c, o) in zip(cases, js_run(source, :kernel, cases; vectors))
                    @test o.error === nothing && !o.inputs_mutated
                    @test o.value === reference(c...)
                end
            end
            @test occursin("for (", source)
            bodies = String[]
            # Keep the weight dynamic and both arms populated. Preparation
            # can otherwise fold a bound arm or remove an empty one.
            for n in (1, 2, 3, 129)
                labels = [isodd(i) ? a : copy(a) for i in 1:2n]
                bound = prepare(row_identity; have = (:rows, :target, :weight),
                                want = :total, bound = (; rows = labels, target = a))
                module_text = ReactiveKernels.js_source(bound; types = (; weight = Int))
                o = only(js_run(module_text, :kernel, [(2,)]))
                @test o.error === nothing && o.value === bound(2) === 2n
                @test occursin("for (", module_text)
                # Repeated rows get an extra multiplicity factor from n = 2.
                n > 1 && push!(bodies, replace(module_text, r"(?m)^const _rk_bound_.*\n\n" => ""))
            end
            @test all(==(first(bodies)), bodies)
        end

        @testset "Float64 identity compares all bits, isequal groups NaNs" begin
            p = plan(identities; have = (:a, :b), want = (:same, :different, :equal))
            native = prepare(p)
            source = ReactiveKernels.js_source(p; types = (Float64, Float64))
            values = [NaN, -NaN, reinterpret(Float64, 0x7ff8000000000001),
                      reinterpret(Float64, 0x7ff8000100000000), -0.0, 0.0, 1.0, Inf]
            cases = [(x, y) for x in values for y in values]
            for (c, o) in zip(cases, js_run(source, :kernel, cases))
                @test o.error === nothing
                @test o.value === native(c...)
            end
            # Optimizing engines can merge the two NaN literals after warmup.
            # Call the module directly to check the optimized comparison too.
            literals = ReactiveKernels.js_source(literal_identity; have = (:x,),
                want = (:positive, :negative), types = (Float64,))
            mktempdir() do dir
                path = joinpath(dir, "literals.mjs")
                write(path, literals, raw"""
                const input = new Float64Array([NaN, -NaN]);
                for (let i = 0; i < 1000000; ++i) {
                  const [pos, neg] = kernel(input[i & 1]);
                  if (pos !== !(i & 1) || neg !== !!(i & 1)) throw Error("NaN sign at " + i);
                }
                """)
                run(`$(ReactiveKernelsJS.default_node()) $path`)
            end
        end

        @testset "errors thrown by a call are its outcome" begin
            o = only(js_run(ECHO, :fail, [([1.5],)]))
            @test o.value === nothing && o.julia_error
            @test o.error == "DomainError" && o.message == "naïve \"quoted\" — 𝑥 = 1.5"
            o = only(js_run(ECHO, :bug, [([1.0],)]))
            @test o.error == "TypeError" && !o.julia_error && !isempty(o.message)
        end

        @testset "the caller's arrays are never changed; a module's changes are reported" begin
            x = [1.0, 2.0]
            for vectors in (:array, :float64array)
                o = only(js_run(ECHO, :mutate, [(x,)]; vectors))
                @test o.inputs_mutated && o.value == [42.0, 2.0]
            end
            @test x == [1.0, 2.0]
            @test !only(js_run(ECHO, :echo, [(x,)])).inputs_mutated
        end

        @testset "a failed run throws JSRunError" begin
            failure(f) = try
                f()
                nothing
            catch e
                e
            end
            e = failure(() -> js_run(ECHO, :missing_entry, [([1.0],)]))
            @test e isa ReactiveKernels.JSRunError && occursin("no function `missing_entry`", e.message)
            e = failure(() -> js_run("export function f( {", :f, [()]))
            @test e isa ReactiveKernels.JSRunError && occursin("does not import", e.message)
            e = failure(() -> js_run("process.exit(3);\nexport function f() { return 1; }", :f, [()]))
            @test e isa ReactiveKernels.JSRunError && occursin("code 3", e.message)
            e = failure(() -> js_run(ECHO, :spin, [([1.0],)]; timeout = 2))
            @test e isa ReactiveKernels.JSRunError && occursin("no answer within", e.message)
            e = failure(() -> js_run(ECHO, :echo, [([1.0],)]; node = joinpath(tempdir(), "no-such-node")))
            @test e isa ReactiveKernels.JSRunError && occursin("could not be started", e.message)
            e = failure(() -> js_run(ECHO, :echo, [([1.0],)]; node = nothing))
            @test e isa ReactiveKernels.JSRunError && occursin("not available", e.message)
        end

        @testset "BigInt values cross as 64-bit Int64" begin
            mod = """
export const INPUTS = [{ name: "k", type: "Int64" }];
export const OUTPUTS = [{ name: "k", type: "Int64" }];
export const RETURNS = "k";
export function id(k) { return k; }
"""
            for v in (typemin(Int64), Int64(-1), Int64(0), typemax(Int64))
                o = only(js_run(mod, :id, [(BigInt(v),)]))
                @test o.error === nothing && o.value === v && !o.inputs_mutated
            end
        end

        @testset "arguments without a JavaScript form are refused" begin
            @test_throws ArgumentError js_run(ECHO, :echo, [(["a" => 1],)])
            @test_throws ArgumentError js_run(ECHO, :echo, [(2^60,)])
            @test_throws ArgumentError js_run(ECHO, :echo, [(typemin(Int64),)])
            @test_throws ArgumentError js_run(ECHO, :echo, [([1.0],)]; vectors = :typed)
        end
    end
end

end
