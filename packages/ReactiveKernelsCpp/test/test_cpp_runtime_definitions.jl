# `cpp_source` of kernels built from an expression, `KernelSpec(expr; mod)`, whose
# steps hold comprehensions and generators. Such a kernel is built without
# Julia's closure lowering, so its generated body calls `Base.Generator` where
# `@kernel` keeps the comprehension, and `cpp_source` refused every one of them
# until 0.1.9 (snag `cpp-kernelspec-c-71f2a11a`). The same definition now gives
# the same C++ either way. What only an expression can have, values bound by
# `bindings`, is compiled in both runtimes and compared with native `prepare`.
module CppRuntimeDefinitionTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

# The definitions' module. The test module's own `shift` is never meant.
module Home
using ReactiveKernels, ReactiveKernelsCpp
shift(x) = x + 0.5
@traceable recorded(x) = x + 0.25
end
shift(x) = error("the definition's `shift` is meant")

const TYPES = (; o = Vector{Int}, w = Vector{Float64}, a = Float64)
const HAVE = (:o, :w, :a)
definition(name, body) = :($name(o::Vector{Int}, w::Vector{Float64}, a::Float64) = begin
    y = $body
    return y
end)
source(kernel, runtime; want = :y) =
    cpp_source(kernel; have = HAVE, want, types = TYPES, runtime, name = :program)
# The source, or the message of the refusal.
answer(kernel, runtime) = try
    string(source(kernel, runtime))
catch error
    error isa CppEmissionError || rethrow()
    "refused: " * sprint(showerror, error)
end

const STEPS = [
    :input => :([2x for x in o]),
    :captured => :([a * x + length(o) for x in o]),
    :indexed => :([w[i] * a for i in eachindex(w)]),
    :earlier_step => :(begin z = 2 .* w; [x + a for x in z] end),
    :typed => :(Float64[x for x in o]),
    :own_variable => :([x for x in w]),
    :input_name => :([a + 1 for a in w] .* a),
    :filtered => :([2x for x in w if x > a]),
    :second_for => :([w[i] * j for i in 1:length(w) for j in 1:i]),
    :nested => :([sum([x * a for x in w]) + x for x in w]),
    :own_local => :([begin q = a * x; q > 0 ? q : -q end for x in w]),
    :let_local => :([let q = a * x; q + q^2 end for x in w]),
    :called => :([recorded(x) + shift(a) for x in w]),
    :sum => :(sum(shift(a) * x for x in w)),
    :sum_init => :(sum(a * x for x in w; init = 1.0)),
    :sum_filtered => :(sum(a * x for x in w if x > 0; init = 0.0)),
    :sum_two => :(sum(w[i] * w[j] for i in 1:length(w), j in 1:length(w))),
    :arm => :(a > 0 ? [a * x for x in w] : [x for x in w]),
    :arm_nested => :(a > 1 ? [a * x for x in w] : a > 0.5 ? w .+ a : [x - a for x in w]),
    :arm_mapped => :(a > 0.5 ? map(x -> recorded(x) * a, w) : w),
    :arm_condition => :(sum(x * x for x in w; init = 0.0) > 10 * a ? w .+ a : w),
    :plate => :(plate(w, Ref(o), a) do x, v, s
        sum([x * u * s for u in v])
    end)]
# Nested arrays and matrices leave through the portable runtime alone.
const PORTABLE_STEPS = [
    :matrix => :([w[i] * w[j] for i in 1:length(w), j in 1:length(o)]),
    :rows => :([[x, a] for x in w]),
    :stacked => :(stack([w[i], a] for i in 1:length(w)))]

@testset "a definition gives the C++ of its `@kernel`" begin
    for (steps, runtimes) in ((STEPS, (:portable, :exceptions)), (PORTABLE_STEPS, (:portable,)))
        @testset "$name, $runtime" for (name, body) in steps, runtime in runtimes
            step = definition(Symbol(:step_, name), body)
            text = answer(KernelSpec(step; mod = Home), runtime)
            @test !startswith(text, "refused")
            @test text == answer(Core.eval(Home, :(@kernel $step)), runtime)
        end
    end
end

# A comprehension that reads the fields of a record, in the kernel's own input and
# in a kernel called with a record that the caller builds.
const Setting = @NamedTuple{x::Vector{Float64}, k::Float64}
@testset "a comprehension over a record's fields" begin
    read = :(read_fields(p::$Setting, w::Vector{Float64}) = begin
        y = [p.k * v + p.x[1] for v in w]
        s = sum(y)
        return s
    end)
    built, authored = KernelSpec(read; mod = Home), Core.eval(Home, :(@kernel $read))
    fields(kernel) = string(cpp_source(kernel; have = (:p, :w), want = :s, runtime = :portable, name = :program))
    @test fields(built) == fields(authored)
    texts = map((built, authored)) do child
        caller = KernelSpec(:(caller(w::Vector{Float64}, a::Float64) = begin
            p = (; x = [a * v for v in w], k = a)
            s = child(p, w)
            return s
        end); mod = Home, bindings = (; child))
        string(cpp_source(caller; have = (:w, :a), want = :s, runtime = :portable, name = :program))
    end
    @test texts[1] == texts[2]
end

# A kernel with a derivative rule. The copy of it that a generated body holds has
# no plan to translate.
@kernel function squashed_graph(x::Float64)
    value::Float64 = inv(1 + exp(-x))
    slope::Float64 = value * (1 - value)
    return value, slope
end
const squashed_rule = scalar_derivative_rule(squashed_graph; primal = :value, partials = (; x = :slope), name = :squashed_rule)
@kernel squashed(x) = begin
    result = squashed_rule(x)
end

# `f` and `child` are bound and are no names of `Home`. `recorded` is one, and
# the binding hides it.
const BINDINGS = (; f = abs2, T = Float64, recorded = abs, squashed,
    child = KernelSpec(:(child(x::Float64) = begin r = shift(2x); return r end); mod = Home),
    doubled = KernelSpec(:(doubled(v::Vector{Float64}) = begin r = 2 .* v; return r end); mod = Home))
const BOUND = [
    :function => :([f(x) for x in w]),
    :hides_global => :([recorded(x) for x in w]),
    :type => :(T[i for i in o if i > 1]),
    :conversion => :([T(i) / 2 for i in o]),
    :kernel => :([child(x) for x in w]),
    :over_kernel => :([x + 1 for x in doubled(w)]),
    :nested => :([sum([child(x * v) for v in w]) + f(x) for x in w]),
    # A name that the element binds itself hides the binding there alone.
    :hidden_by_local => :([begin f = x + 1; 2f end for x in w] .* f(a)),
    :hidden_by_let => :([let f = x + 1; 2f end for x in w] .* f(a)),
    :hidden_by_variable => :([f + 1 for f in w] .* f(a)),
    :arms => :(a > 0.5 ? [f(x) for x in w] : [child(x) for x in w]),
    # `cpp_source` refused a rule in a function, with "a derivative region's
    # argument count differs from its source plan".
    :rule => :([squashed(x) for x in w]),
    :rule_mapped => :(map(x -> squashed(x) * a, w)),
    :rule_summed => :(sum(x -> squashed(x), [a, 0.5]) .* w)]
const INPUTS = (([1, 2, 3], [0.5, -2.0, 4.0], 0.25), ([4, 5], [1.0, 2.0, 0.75, -3.0], 1.25),
                (Int[], Float64[], 0.75))

# One number that depends on each entry, its position and the number of entries.
bound_definition(name, body) = :($name(o::Vector{Int}, w::Vector{Float64}, a::Float64) = begin
    y = $body
    total = sum(y .* (1:length(y))) + 0.001 * length(y)
    return total
end)
# The kernel of a `Procedure` that calls `kernel`. It splices the steps of `kernel`.
procedure(kernel) = KernelSpec(ReactiveKernels.Procedures.Procedure(:calls;
    inputs = [:o => Vector{Int}, :w => Vector{Float64}, :a => Float64], outputs = :total,
    body = [ReactiveKernels.Procedures.Call(:total, KernelCallee(kernel; want = :total), HAVE)]))
function called(f, runtime, (o, w, a))
    runtime === :exceptions && return ccall(f, Cdouble,
        (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Cdouble), o, length(o), w, length(w), a)
    out = Ref(NaN)
    status = ccall(f, Cint, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                   o, length(o), w, length(w), a, out)
    status == 0 ? out[] : error("status $status")
end

@testset "comprehensions that read `bindings`, $runtime" for (runtime, flags) in
        ((:portable, ["-fno-exceptions"]), (:exceptions, String[]))
    alone = [name => KernelSpec(bound_definition(Symbol(:bound_, name), body); mod = Home, bindings = BINDINGS)
             for (name, body) in BOUND]
    # The branches of a `@kernel`, which a procedure's kernel splices. Their closures are
    # Julia's own. The inputs take every arm.
    append!(alone, [Symbol(:authored_, name) => Core.eval(Home, :(@kernel $(bound_definition(Symbol(:authored_, name), body))))
                    for (name, body) in STEPS if startswith(String(name), "arm_")])
    kernels = [[(name, kernel, :total) for (name, kernel) in alone];
               [(Symbol(:called_, name), procedure(kernel), :result) for (name, kernel) in alone]]
    sources = [string(cpp_source(kernel; have = HAVE, want, types = TYPES, runtime, name = Symbol(:bound_, name)))
               for (name, kernel, want) in kernels]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            file, lib = joinpath(dir, "bound.cpp"), joinpath(dir, "bound." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O0 -fPIC -shared $flags $file -o $lib`)
            Libdl.dlopen(lib) do handle
                @testset "$name" for (name, kernel, want) in kernels
                    native = prepare(kernel; have = HAVE, want)
                    for input in INPUTS
                        @test called(Libdl.dlsym(handle, Symbol(:bound_, name)), runtime, input) ≈ native(input...)
                    end
                end
            end
        end
    end
end

# A definition that a procedure calls has the C++ of its `@kernel` there.
@testset "a definition called by a procedure, $runtime" for runtime in (:portable, :exceptions)
    @testset "$name" for (name, body) in STEPS
        step = bound_definition(Symbol(:called_, name), body)
        texts = map((KernelSpec(step; mod = Home), Core.eval(Home, :(@kernel $step)))) do kernel
            try
                string(cpp_source(procedure(kernel); have = HAVE, want = :result, runtime, name = :program))
            catch error
                error isa CppEmissionError || rethrow()
                "refused: " * sprint(showerror, error)
            end
        end
        @test !startswith(texts[1], "refused")
        @test texts[1] == texts[2]
    end
end

# A captured number is refused under the name that the definition gives it.
@testset "a bound number stays an input" begin
    kernel = KernelSpec(definition(:scaled, :([scale * x for x in w])); mod = Home, bindings = (; scale = 1.5))
    @test_throws "captured numerical value `scale` must remain a runtime HAVE input" source(kernel, :portable)
end
end
