module TestJSNames

# The names `js_source` gives a module's helpers. A helper is named after its
# Julia function and numbered within the module, a keyword function's body
# included, so the module's text does not depend on what its package lowered
# before the function (snag `js-source-helper-9ded7ee1`). And no local of a
# function that calls a helper takes the helper's name, which would shadow it.

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing
const V = Vector{Float64}

# A keyword function's body method is lowered as `#rinse#<n>`, `<n>` counting
# the functions lowered before it. The two modules define the same `rinse` and
# kernel; `Later` defines keyword functions ahead of them, which moves that
# count, as unrelated code included earlier in a package does.
module First
using ReactiveKernels
function rinse(rain; rate, decay = 0.5)
    out = similar(rain)
    for i in eachindex(rain)
        out[i] = rain[i] * rate * decay
    end
    return out
end
@kernel picture(rain, rate) = begin
    wet = rinse(rain; rate)
    return wet
end
end

module Later
using ReactiveKernels
filler_1(x; a = 1) = a * x
filler_2(x; a = 2) = a * x
filler_3(x; a = 3) = a * x
filler_4(x; a = 4) = a * x
function rinse(rain; rate, decay = 0.5)
    out = similar(rain)
    for i in eachindex(rain)
        out[i] = rain[i] * rate * decay
    end
    return out
end
@kernel picture(rain, rate) = begin
    wet = rinse(rain; rate)
    return wet
end
end

rinse_source(k) = ReactiveKernels.js_source(k; have = (:rain, :rate), want = :wet,
                                            types = (; rain = V, rate = Float64), name = :picture)

# Functions called by module name, so a kernel input and a helper's argument
# can be named after one: the reporter's `P.washout(rain; ...)` beside an
# input `washout`.
module Physics
rinse(rain; rate) = [r * rate for r in rain]
square(x) = x * x
decay(t, y, rate) = -rate .* y
end
const P = Physics

@kernel js_names_input(rain, rinse, rate) = begin
    wet = P.rinse(rain; rate = rate * rinse)
    return wet
end

js_names_twice(square) = square + P.square(square)
@kernel js_names_param(x) = begin
    a = P.square(x)
    b = js_names_twice(a)
    return b
end

# An ODE's right-hand side is translated in a JavaScript function of its own.
@kernel js_names_ode(times, decay) = begin
    values = rk_ode_rk45_tol(P.decay, [2.0], 0.0, times, 1e-9, 1e-11, 100000, decay)
    path = values[:, 1]
    return path
end

# The body of function `name` in `source`.
body(source, name) = (i = findfirst("function " * name * "(", source);
                      source[i[1]:findnext("\n}\n", source, i[1])[end]])

@testset "js_source names helpers within the module" begin
    @testset "a keyword helper's name does not depend on what was lowered before it" begin
        # the lowered bodies are numbered differently, so the test can fail
        # (`#rinse#1`, and `#rinse#kw_body#1` from Julia 1.14 on)
        lowered(m) = only(filter(n -> occursin(r"^#rinse#(kw_body#)?\d+$", String(n)), names(m; all = true)))
        @test lowered(First) != lowered(Later)
        a, b = rinse_source(First.picture), rinse_source(Later.picture)
        @test a == b
        @test occursin("function rinse(rate, decay, rain) {", a)
        @test !occursin(r"rinse_\d", a)
    end

    @testset "a helper is not shadowed by an input of the function calling it" begin
        source = ReactiveKernels.js_source(js_names_input; have = (:rain, :rinse, :rate), want = :wet,
                                           types = (; rain = V, rinse = Float64, rate = Float64), name = :picture)
        # the input keeps its name; the helper takes the next free one
        @test occursin("export function picture(rain, rinse, rate) {", source)
        @test occursin("function rinse_2(rate, rain) {", source)
        if NODE
            native = prepare(js_names_input; have = (:rain, :rinse, :rate), want = :wet)
            case = ([1.0, 2.0, 4.0], 0.5, 3.0)
            r = only(ReactiveKernels.js_run(source, :picture, [case]))
            @test r.error === nothing
            @test r.value ≈ native(case...)
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "an ODE's right-hand side is not shadowed by an input" begin
        source = ReactiveKernels.js_source(js_names_ode; have = (:times, :decay), want = :path,
                                           types = (; times = V, decay = Float64), name = :picture)
        @test occursin("export function picture(times, decay) {", source)
        @test occursin("function decay_2(t, y, rate) {", source)
        if NODE
            times = [0.5, 1.0, 2.0]
            r = only(ReactiveKernels.js_run(source, :picture, [(times, 0.7)]))
            @test r.error === nothing
            @test isapprox(r.value, 2 .* exp.(-0.7 .* times); rtol = 1e-6)
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "a local does not shadow a helper named before it" begin
        source = ReactiveKernels.js_source(js_names_param; have = (:x,), want = :b, types = (; x = Float64),
                                           name = :picture)
        @test occursin("function square(x) {", source)
        twice = body(source, "js_names_twice")
        @test occursin("function js_names_twice(square_2) {", twice) && occursin("square(square_2)", twice)
        if NODE
            native = prepare(js_names_param; have = (:x,), want = :b)
            r = only(ReactiveKernels.js_run(source, :picture, [(3.0,)]))
            @test r.error === nothing
            @test r.value == native(3.0)
        else
            @test_skip "no node on the PATH"
        end
    end
end

end
