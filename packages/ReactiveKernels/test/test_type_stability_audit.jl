module CompilerAuditTests
using ReactiveKernels, Test

module ConstantReturns
using ReactiveKernels

integer(x) = 1
nothing_value(x) = nothing
tuple_value(x) = (:constant, 1.0)
folded(x) = one(x)

const counter = Ref(0)
function with_effect(x)
    counter[] += 1
    1
end

function unstable_effect(x)
    counter[] += Base.inferencebarrier(x)
    1
end

@kernel constant_kernel(x::Float64) = begin
    y = one(x)
    return y
end
@kernel literal_kernel() = 42
end

@testset "type-stability audit of constant returns" begin
    K = ConstantReturns
    for f in (K.integer, K.nothing_value, K.tuple_value, K.folded, K.with_effect)
        @test isempty(ReactiveKernels._code_findings(f, (Float64,)))
    end
    # Returning a constant must not hide dynamic work before the return.
    found = ReactiveKernels._code_findings(K.unstable_effect, (Int,))
    @test any(f -> f.kind === :dynamic, found)
    @test K.counter[] == 0 # Auditing only infers; it must not execute effects.
    kernel = @test_logs min_level = Base.CoreLogging.Warn prepare(
        K.constant_kernel; type_stability = :error)
    @test kernel(2.0) === 1.0
    literal = @test_logs min_level = Base.CoreLogging.Warn prepare(
        K.literal_kernel; type_stability = :error)
    @test literal() === 42
end

module Inlining
const scale = Ref{Any}(2.0)
@inline leaf(x) = (scale[] * x)::Float64
@inline middle(x) = leaf(x) + 1.0
outer(x) = middle(x) - 1.0
untyped = 2.0
read_global(x) = untyped * x

function logged(x)
    x < 0 && @warn "negative input" shown = string(Base.inferencebarrier(x))
    2.0 * x
end
function logged_dynamic(x)
    x < 0 && @warn "negative input" x
    leaf(x)
end
end

@testset "type-stability audit follows compiler debug info" begin
    ci = first(only(code_typed(Inlining.outer, (Float64,);
                               optimize = true, debuginfo = :source)))
    chains = [[f.name for f in ReactiveKernels._code_frames(ci, i)]
              for i in eachindex(ci.code)]
    @test any(chain -> :leaf in chain && :middle in chain, chains)
    @test any(f -> f.kind === :dynamic,
              ReactiveKernels._code_findings(Inlining.outer, (Float64,)))
    # Walking debug info must preserve the logging exemption without hiding
    # a dynamic call in the same function's own code.
    @test isempty(ReactiveKernels._code_findings(Inlining.logged, (Float64,)))
    found = ReactiveKernels._code_findings(Inlining.logged_dynamic, (Float64,))
    @test any(f -> f.kind === :dynamic, found)
    @test all(f -> !occursin("shouldlog", f.statement), found)
    found = ReactiveKernels._code_findings(Inlining.read_global, (Float64,))
    @test any(f -> f.kind === :nonconcrete && occursin("untyped", f.statement), found)
    @test any(f -> f.kind === :dynamic, found)
end

# Each of these checks whether arrays share memory. On Julia 1.11 that check asks
# the runtime for the owner of an array's memory, whose type is not inferred.
module Aliasing
using ReactiveKernels

gathered(a, i) = sum(view(a, i))
dotted(x, y) = x .+ y
assigned(x, y) = (x .= y .* 2.0; nothing)

@kernel group_effects(coefficients::Vector{Float64}, effects::Vector{Float64},
        design::Matrix{Float64}, group::Vector{Int}, observed::Vector{Float64}) = begin
    location = design * coefficients .+ effects[group]
    squares = plate(location, observed) do mu, y
        square::Float64 = (y - mu)^2
        square
    end
    total::Float64 = sum(squares)
    return total
end

@static if isdefined(Core, :GenericMemory)
    owner(x) = ccall(:jl_genericmemory_owner, Any, (Any,), x.ref.mem)
    dispatched(x) = length(owner(x))::Int
    function merged(x, other)
        value = length(other) > 1 ? owner(x) : other
        return value === x ? 1.0 : 2.0
    end
end
end

@testset "Julia's check for shared memory is type stable" begin
    A = Aliasing
    all_code = ReactiveKernels._code_recursion(Val(:all))
    V = Vector{Float64}
    for (f, types) in ((A.gathered, (V, Vector{Int})), (A.dotted, (V, V)),
                       (A.assigned, (V, V)))
        @test isempty(ReactiveKernels._code_findings(f, types; recurse = all_code))
    end
    kernel = @test_logs min_level = Base.CoreLogging.Warn prepare(
        A.group_effects; type_stability = :error)
    @test kernel([1.0, 2.0], [10.0, 20.0], [1.0 0.0; 0.0 1.0], [2, 1], [20.0, 10.0]) == 5.0
    # What a program does with the owner is still reported.
    @static if isdefined(Core, :GenericMemory)
        found = ReactiveKernels._code_findings(A.dispatched, (V,))
        @test any(f -> f.kind === :dynamic, found)
        found = ReactiveKernels._code_findings(A.merged, (V, V))
        @test any(f -> f.kind === :nonconcrete && !occursin("owner", f.statement), found)
    end
end

module InlinedJulia
const hidden = Ref{Any}(2.0)

# Each of these makes untyped storage in Julia's own code and returns a number.
duplicate(x) = sum(deepcopy(x))
function threaded(x)
    y = similar(x)
    @sync for i in eachindex(x)
        Threads.@spawn y[$i] = 2 * x[$i]
    end
    sum(y)
end

# The caller's own untyped vector, though Julia's constructor makes it.
function kept(x)
    v = Vector{Any}(undef, 1)
    v[1] = x
    v[1]::Float64
end
# One call of Julia's hands an untyped value to another.
handed(x::Vector{Any}) = isnothing(first(x))
# `map` over a tuple is Julia's code too, and it calls `abs` at run time.
dispatched(x) = (map(abs, (x, hidden[]));  x)
end

# Snag `largest-eigenval-0e9032d8`: whether Julia calls or inlines a function of
# its own must not decide whether that function's storage is a finding.
@testset "untyped storage private to Julia's own code is not the caller's" begin
    J = InlinedJulia
    audit(f, types) = ReactiveKernels._code_findings(f, types;
        recurse = ReactiveKernels._code_recursion(Val(:all)))
    untyped(T) = T !== Union{} && T <: AbstractArray && !isconcretetype(eltype(T))
    # The storage is in the compiled code of both, so the audit meets it.
    for (f, makes) in ((J.duplicate, :IdDict), (J.threaded, :Channel))
        ci = first(only(code_typed(f, (Vector{Float64},); optimize = true, debuginfo = :source)))
        stored = [i for i in eachindex(ci.code)
                  if untyped(Core.Compiler.widenconst(ci.ssavaluetypes[i]))]
        @test !isempty(stored)
        @test all(i -> any(frame -> frame.name === makes, ReactiveKernels._code_frames(ci, i)),
                  stored)
        readers = ReactiveKernels._code_unstable_readers(ci, ReactiveKernels._code_returning(ci))
        @test all(i -> !isempty(readers[i]) &&
                       ReactiveKernels._code_julia_private(ci, i, readers[i]), stored)
        @test isempty(audit(f, (Vector{Float64},)))
    end
    @test J.duplicate([1.0, 2.0]) == 3.0
    @test J.threaded([1.0, 2.0]) == 6.0

    # What the caller or another call reads is still reported.
    @test any(f -> untyped(f.type), audit(J.kept, (Float64,)))
    @test any(f -> f.type === Any, audit(J.handed, (Vector{Any},)))
    # So is a call dispatched at run time, also inside Julia's own code.
    found = filter(f -> f.kind === :dynamic, audit(J.dispatched, (Float64,)))
    @test any(f -> first(f.location).name === :map, found)
end

module Located
using ReactiveKernels
const scale = Ref{Any}(2.0)

@inline leaf(x) = (scale[] * x)::Float64
@inline middle(x) = leaf(x) + 1.0
outer(x) = middle(x) - 1.0

# A splat into a typed array literal, inlined into the program that calls it:
# the method a finding names is then the prepared program's entry call.
@inline harmonics(K) = Float64[repeat(1:K, 2)...]
@kernel splat_kernel(K::Int) = begin
    h = harmonics(K)
    total = sum(h)
    return total
end

# Lowering records a macro expansion as a frame when the macro is written in
# another file than its call.
include_string(@__MODULE__, """
    macro scaled(x)
        quote
            scale[] * \$(esc(x))
        end
    end
    """, "scaled_macro.jl")
@inline expanded(x) = @scaled(x)::Float64
outer_expanded(x) = expanded(x) - 1.0
end

@testset "a code finding names its statement's source, innermost frame first" begin
    file = Symbol(@__FILE__)
    frame(f) = let m = only(methods(f))
        ReactiveKernels._CodeFrame(m.name, file, m.line)
    end
    found = ReactiveKernels._code_findings(Located.outer, (Float64,))
    finding = only(filter(f -> f.kind === :dynamic, found))
    # `leaf` and `middle` are inlined, so the method names only the entry call.
    @test finding.method == "call"
    # `outer`'s frame is the line of its body, which is its definition's line.
    @test finding.location ==
          [frame(Located.leaf), frame(Located.middle), frame(Located.outer)]
    @test sprint(show, finding) ==
          "dynamic in call %$(finding.index) :: Any  $(finding.statement)" *
          "  at leaf @ $file:$(only(methods(Located.leaf)).line)"

    # A macro expansion is a frame between the functions it lies in: its line is
    # the one in the macro's `quote`, then the call's.
    found = ReactiveKernels._code_findings(Located.outer_expanded, (Float64,))
    location = only(filter(f -> f.kind === :dynamic, found)).location
    @test location == [
        ReactiveKernels._CodeFrame(Symbol("macro expansion"), Symbol("scaled_macro.jl"), 3),
        frame(Located.expanded), frame(Located.outer_expanded)]

    # The reported shape: a typed array splat, inlined into the entry call.
    e = try
        prepare(Located.splat_kernel; type_stability = :error,
                type_stability_level = :all)
        nothing
    catch err
        err
    end
    @test e isa TypeInstabilityError
    message = only(e.messages)
    @test occursin("The prepared program's entry call is not type stable", message)
    @test occursin("is a call dispatched at run time: `Core._apply_iterate", message)
    # The helper's frame comes first, directly under the statement.
    line = only(methods(Located.harmonics)).line
    @test occursin("`\n      at harmonics @ $file:$line\n", message)

    # The warning is the refusal's text.
    @test_logs (:warn, message) prepare(Located.splat_kernel;
                                        type_stability_level = :all)

    # A warning is once per finding: the same statement written elsewhere is
    # another finding, and repeats of one location stay one warning.
    report(found) = ReactiveKernels._report_type_stability((), found, :warn)
    statement(line) = ReactiveKernels._CodeFinding(
        :dynamic, "call", 1, Any, "f(_2)",
        [ReactiveKernels._CodeFrame(:f, :client, line)])
    @test_logs (:warn, r"at f @ client:1") (:warn, r"at f @ client:2") begin
        report([statement(1)])
        report([statement(2)])
        report([statement(1)])
    end
end

module Reached
using ReactiveKernels
const scale = Ref{Any}(2.0)

# A helper the prepared program calls, not inlined: its finding is in its own
# method, which alone does not say which statement of the program calls it.
@noinline helper(x) = (scale[] * x)::Float64
@kernel helper_kernel(a::Float64, n::Int) = begin
    mu = helper(a)
    nu = helper(n)
    total = mu + nu
    return total
end

# A keyword method that passes its varargs on, as `MutatingFunctions.apply!!`
# does: Julia compiles it for `Vararg{Any}` whatever the call passes, so the
# splat in it dispatches at run time (MutatingFunctions snag
# `reactivekernels-fa93ad90`).
# The `@noinline` keeps that compiled body a call of its own here, as it is in
# the reported program, where it was not inlined.
apply(::Nothing, f, args...; kwargs...) = (@noinline; f(args...; kwargs...))
struct Gather end
(::Gather)(x, i) = x[i]
@inline gathered(x, i) = apply(nothing, Gather(), x, i)
@kernel gather_kernel(x::Vector{Float64}, i::Vector{Int}) = begin
    g = gathered(x, i)
    total = sum(g)
    return total
end
end

# Snag `located-the-caus-a708f08d`: a finding in a callee names the calls that
# reach it from the prepared program, with the argument types each passes.
@testset "a code finding in a callee names the calls that reach it" begin
    refusal(kernel) = try
        prepare(kernel; type_stability = :error, type_stability_level = :all)
        nothing
    catch err
        err
    end
    file = @__FILE__
    helper_line = only(methods(Reached.helper)).line

    # One message per signature the helper is compiled for, each with its call.
    e = refusal(Reached.helper_kernel)
    @test e isa TypeInstabilityError
    @test length(e.messages) == 2
    for (T, value) in ((Float64, "mu"), (Int, "nu"))
        message = only(filter(m -> occursin("`invoke helper(::$T)`", m), e.messages))
        @test occursin("Reached.helper @ $file:$helper_line` is not type stable", message)
        @test occursin("The prepared program reaches it through these calls, " *
                       "outermost first:", message)
        # The call names the value whose statement makes it, then its frames,
        # among them that statement's scope.
        @test occursin(Regex("\\n  - in [^\\n]*: `invoke helper\\(::$T\\)`\\n" *
                             "      computing `$value`\\n(      at .*\\n)*" *
                             "      at macro expansion @ rk:$value:"), message)
        # The call passes exactly the signature it calls.
        @test !occursin("called with", message)
    end
    kernel = ReactiveKernels._with_type_stability(() -> prepare(Reached.helper_kernel),
                                                  nothing, :values)
    found = ReactiveKernels._code_findings(kernel, (Float64, Int);
        recurse = ReactiveKernels._code_recursion(Val(:all)))
    helper_findings = filter(f -> occursin("Reached.helper @", f.method), found)
    @test !isempty(helper_findings)
    for f in helper_findings
        # Outermost first: the entry call's, down to the call of the helper.
        @test first(f.calls).method == "call"
        @test startswith(last(f.calls).statement, "invoke helper(")
    end
    @test all(f -> isempty(f.calls), filter(f -> f.method == "call", found))

    # A method compiled for wider types than its call passes: the call's own
    # argument types are written out beside the signature it calls.
    e = refusal(Reached.gather_kernel)
    @test e isa TypeInstabilityError
    message = only(e.messages)
    @test occursin("is a call dispatched at run time: `Core._apply_iterate", message)
    @test occursin(r"`invoke [^`]*apply[^`]*\(::Nothing, ::[^`]*Gather, " *
                   r"::Vector\{Float64\}, ::Vararg\{Any\}\)`\n      computing `g`\n" *
                   r"      called with `[^`]*apply[^`]*\(::Nothing, ::[^`]*Gather, " *
                   r"::Vector\{Float64\}, ::Vector\{Int64\}\)`\n", message)
    @test occursin(Regex("\\n      at gathered @ $file:" *
                         "$(only(methods(Reached.gathered)).line)\\n"), message)
    # The keyword method still runs.
    gather = ReactiveKernels._with_type_stability(() -> prepare(Reached.gather_kernel),
                                                  nothing, :values)
    @test gather([1.0, 2.0, 3.0], [1, 3]) == 4.0

    # The warning is once per call path: the same finding reached through
    # another call warns again.
    report(found) = ReactiveKernels._report_type_stability((), found, :warn)
    frame = ReactiveKernels._CodeFrame(:f, :client, 1)
    reached(line) = ReactiveKernels._CodeFinding(
        :dynamic, "f", 1, Any, "g(_2)", [frame],
        [ReactiveKernels._CodeCall("call", "invoke f(::Int64)", "",
                                   [ReactiveKernels._CodeFrame(:caller, :client, line)])])
    @test_logs (:warn, r"at caller @ client:7") (:warn, r"at caller @ client:8") begin
        report([reached(7)])
        report([reached(8)])
        report([reached(7)])
    end
end

module DiagnosticFormatting
const shows = Ref(0)
const scale = Ref{Any}(2.0)
struct Value
    x::Float64
end
function Base.show(io::IO, ::Type{Value})
    shows[] += 1
    print(io, "DiagnosticFormatting.Value")
end
@noinline stable_leaf(x::Value) = x.x + 1.0
stable(x::Value) = stable_leaf(x)
@noinline unstable_leaf(x::Value) = (scale[] * x.x)::Float64
unstable(x::Value) = unstable_leaf(x)
end

@testset "call diagnostics are formatted only for findings" begin
    RK = ReactiveKernels
    D = DiagnosticFormatting
    recurse = RK._rk_or_generated(D)
    D.shows[] = 0
    @test isempty(RK._code_findings(D.stable, (D.Value,); recurse))
    @test D.shows[] == 0

    found = RK._code_findings(D.unstable, (D.Value,); recurse)
    @test !isempty(found)
    @test D.shows[] > 0
    @test any(f -> any(c -> occursin("DiagnosticFormatting.Value", c.statement),
                      f.calls), found)
    @test all(f -> isempty(f.calls) || first(f.calls).method == "call", found)
end

module Recursions
using ReactiveKernels
const hidden = Ref{Any}(2.0)

# Each call ends with `n`, but its argument types grow at every call.
@traceable nest(x, acc, n) = n == 0 ? sum(x) : nest(x, (n, acc), n - 1)
compose(f, n) = n == 0 ? f(1.0) : compose(x -> f(x) + 1, n - 1)
count_up(::Val{N}, n) where {N} = n == 0 ? N : count_up(Val(N + 1), n - 1)
branch(x, n) = n == 0 ? 1.0 : branch((x, 1), n - 1) + branch((1, x), n - 1)
even(x, n) = n == 0 ? 1.0 : odd((x,), n - 1)
@noinline odd(x, n) = n == 0 ? 2.0 : even((x, 1.0), n - 1)
struct Wrapped{F}
    f::F
end
(w::Wrapped)(n::Int) = n == 0 ? 1.0 : Wrapped(w)(n - 1)
hidden_nest(x, acc, n) =
    n == 0 ? (hidden[] * x)::Float64 : hidden_nest(x, (n, acc), n - 1)

# Recursions that end by their types: only the last call has the finding.
@noinline leaf(x) = Float64(x)
@noinline leaf(x::Bool) = (hidden[] * x)::Float64
@noinline take_apart(::Tuple{}) = 0.0
@noinline take_apart(t::Tuple) = leaf(first(t)) + take_apart(Base.tail(t))
@noinline collect_leaves(acc, ::Tuple{}) = length(acc)
@noinline collect_leaves(acc, t::Tuple) =
    collect_leaves((acc..., (leaf(first(t)), acc)), Base.tail(t))::Int
@noinline position(t, ::Val{I}) where {I} =
    I > length(t) ? 0.0 : leaf(t[I]) + position(t, Val(I + 1))::Float64

@kernel grows(x::Vector{Float64}) = begin
    s::Float64 = nest(x, (), 2)
end
@kernel hidden_grows(x::Float64) = begin
    s::Float64 = hidden_nest(x, (), 2)
end
end

# Snag `type-audit-growi-e1152d8a`: the audit followed a recursion whose types
# grow for ever, so `prepare` did not return.
@testset "the audit of a recursion ends" begin
    RK, R = ReactiveKernels, Recursions
    recurse = RK._code_recursion(Val(:all))
    audit(f, types) = RK._code_findings(f, types; recurse)

    @testset "with argument types that grow" begin
        # The audit of each must return. None has a finding, except that Julia
        # does not infer the results of two.
        @test isempty(audit(R.nest, (Vector{Float64}, Tuple{}, Int)))
        @test isempty(audit(R.branch, (Int, Int)))
        @test isempty(audit(R.even, (Int, Int)))
        @test isempty(audit(R.Wrapped(sin), (Int,)))
        @test audit(R.compose, (typeof(sin), Int)) isa Vector
        @test audit(R.count_up, (Val{0}, Int)) isa Vector
        kernel = prepare(R.grows)
        @test kernel([1.0, 2.0]) === 3.0

        # A finding in the body is reported from the first levels, not lost.
        found = audit(R.hidden_nest, (Float64, Tuple{}, Int))
        @test any(f -> f.kind === :dynamic, found)
        @test 1 <= maximum(f -> length(f.calls), found) <= RK._CODE_FINDINGS_MAX_GROWTH
        @test_throws TypeInstabilityError prepare(R.hidden_grows; type_stability = :error)
    end

    @testset "that ends by its types, followed to its end" begin
        entries = (ntuple(i -> isodd(i) ? 1.0 : i, 12)..., true)
        T = typeof(entries)
        reaches_leaf(found) =
            any(f -> f.kind === :dynamic && occursin("leaf", f.method), found)
        @test reaches_leaf(audit(R.take_apart, (T,)))
        @test reaches_leaf(audit(R.collect_leaves, (Tuple{}, T)))
        @test reaches_leaf(audit(R.position, (T, Val{1})))
    end

    @testset "one signature outgrows another" begin
        nest = only(methods(R.nest))
        counts(types...) = RK._code_signature_counts(nest, Tuple{typeof(R.nest),types...})
        outgrows(new, old) = RK._code_outgrows(counts(new...), counts(old...))
        one_level, two_levels = Tuple{Int,Tuple{}}, Tuple{Int,Tuple{Int,Tuple{}}}
        @test outgrows((Int, two_levels, Int), (Int, one_level, Int))
        @test !outgrows((Int, one_level, Int), (Int, two_levels, Int))
        @test !outgrows((Int, one_level, Int), (Int, one_level, Int))
        # One argument grows while another shrinks, or names another type.
        @test !outgrows((Int, two_levels, Tuple{}), (Int, one_level, Tuple{Int}))
        @test !outgrows((Float64, two_levels, Int), (Int, one_level, Int))
        # Two programs whose types differ by their ids.
        @test !outgrows((Val{(0x01, 0x02)}, two_levels, Int), (Val{(0x01, 0x03)}, one_level, Int))
        # An `Int` counts once per 32.
        @test !outgrows((Val{31}, Int, Int), (Val{1}, Int, Int))
        @test outgrows((Val{64}, Int, Int), (Val{1}, Int, Int))
        @test outgrows((Val{typemin(Int)}, Int, Int), (Val{1}, Int, Int))
    end
end

end # module CompilerAuditTests
