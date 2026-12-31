module TypeStabilityWarningTests
using ReactiveKernels, Test
const RK = ReactiveKernels

module FreshPrograms
using ReactiveKernels
const RGF = ReactiveKernels.RuntimeGeneratedFunctions
RGF.init(@__MODULE__)
const scale = Ref{Any}(2.0)
@noinline leaf(x) = (scale[] * x)::Float64
@noinline caller(f, x) = f(x)
entry(f, x) = caller(f, x)
fresh(i) = RGF.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__,
                                      :(x -> leaf(x) + $i))
end

@testset "fresh generated programs warn once per source call path" begin
    F = FreshPrograms
    reports = map(1:100) do i
        f = F.fresh(i)
        @test f(3.0) == 6.0 + i
        found = RK._code_findings(F.entry, (typeof(f), Float64);
                                 recurse = RK._rk_or_generated(F))
        filter(f -> startswith(f.method, "$(F).leaf @"), found)
    end
    @test all(!isempty, reports)
    @test length(unique(first(found).calls for found in reports)) == 100
    @test length(unique(RK._code_warning_id(first(found).method, found)
                        for found in reports)) == 1
    @test_logs (:warn, r"leaf.*not type stable"s) begin
        for found in reports
            RK._report_type_stability((), found, :warn)
        end
    end
    # Refusals are never suppressed by the warning's identity or maxlog.
    for found in reports
        @test_throws TypeInstabilityError RK._report_type_stability(RK._UninferredValue[], found, :error)
    end
end

function finding(; signature = "Int64", callerline = 7, callindex = 1,
                 sourceline = 11, index = 2, kind = :dynamic, scope = "mu")
    RK._CodeFinding(kind, "Client.leaf @ client.jl:10", index, Any,
        "invoke g(::$signature)", [RK._CodeFrame(:leaf, :client, sourceline)],
        [RK._CodeCall("call", "invoke caller(::$signature)", "caller(::$signature)",
                      [RK._CodeFrame(:caller, :client, callerline),
                       RK._CodeFrame(Symbol("macro expansion"), Symbol("rk:$scope"), 1)],
                      callindex)])
end

@testset "source identity keeps distinct failures and callers" begin
    reports = [[finding()], [finding(signature = "Float64")],
               [finding(callerline = 8)], [finding(callindex = 2)],
               [finding(sourceline = 12)], [finding(index = 3)],
               [finding(kind = :root)], [finding(scope = "nu")],
               [finding(), finding(index = 3)]]
    logger = Test.TestLogger(; respect_maxlog = true)
    Base.CoreLogging.with_logger(logger) do
        for _ in 1:2, found in reports
            RK._report_type_stability((), found, :warn)
        end
    end
    @test length(logger.logs) == 8
    @test all(log -> log.group == :type_stability, logger.logs)
    @test occursin("computing `mu`", first(logger.logs).message)
    # Small warnings retain the full diagnostic, including short signatures.
    @test first(logger.logs).message == RK._code_finding_message(first(reports[1]).method,
                                                               reports[1])
    within_budget = [finding(signature = repeat("X", 600))]
    @test RK._code_finding_warning(first(within_budget).method, within_budget) ==
          RK._code_finding_message(first(within_budget).method, within_budget)
end

module OpenFields
struct Weights; w::AbstractVector{Float64}; end
struct Typed{W<:AbstractVector{Float64}}; w::W; end
@noinline first_weight(m, v) = (m.w[1] * v)::Float64
either(flag) = flag ? 1 : 2.0
@noinline one_of_two(flag, v) = (Base.inferencebarrier(either(flag)) * v)::Float64
@noinline function captured(v)
    total = 0.0
    foreach(x -> (total += x), (v, v))
    total::Float64
end
end

@testset "a field of an abstract type is named as a way to a wrong generated gradient" begin
    M = OpenFields
    ask(f, types...) = RK._code_findings(f, types; recurse = RK._rk_or_generated(M))
    said(found) = RK._code_finding_message(first(found).method, found)
    open = ask(M.first_weight, M.Weights, Float64)
    message = said(open)
    @test occursin("gradient from `gradient_kernel` can be wrong too", message)
    @test occursin("writes into an array the kernel reads", message)
    @test occursin("with its full type", message) && occursin("type parameter of the struct", message)
    # Both ways out that it names leave nothing to warn about.
    @test isempty(ask(M.first_weight, M.Typed{Vector{Float64}}, Float64))
    # Another call that is not type stable has no such field.
    other = ask(M.one_of_two, Bool, Float64)
    @test !isempty(other) && !occursin("gradient_kernel", said(other))
    # A captured variable that is assigned again is read with `getfield` too.
    boxed = ask(M.captured, Float64)
    @test any(f -> occursin("getfield(", f.statement), boxed) && !occursin("gradient_kernel", said(boxed))
    @test_logs (:warn, r"`gradient_kernel` can be wrong too") RK._report_type_stability((), open, :warn)
end

struct HugeInferredType end
Base.show(io::IO, ::Type{HugeInferredType}) = print(io, "Huge{", repeat("α", 20_000), "}")

@testset "warning budgets preserve full refusal diagnostics" begin
    huge = "invoke generated(" * repeat("λ", 300_000) * ", LAST_ARGUMENT)"
    frames = [RK._CodeFrame(:leaf, :client, i) for i in 1:20]
    calls = [RK._CodeCall("Client.caller", huge, huge, frames, i) for i in 1:20]
    found = [RK._CodeFinding(:root, "Client.leaf", i, HugeInferredType,
                            huge, frames, calls) for i in 1:20]
    message = RK._code_finding_warning("Client.leaf", found)
    @test isvalid(message)
    @test ncodeunits(message) <= 8192
    @test occursin("Client.leaf", message)
    @test occursin("return an incorrect gradient", message)
    @test occursin("at leaf @ client:1", message)
    @test occursin("summarized", message)
    @test occursin("TypeInstabilityError.messages", message)
    @test occursin("type_stability = :error", message)
    @test occursin("LAST_ARGUMENT", message)
    @test occursin("16 findings summarized", message)
    @test occursin("16 calls summarized", message)

    # Use one large finding for the full diagnostic: no field or frame is lost.
    f = only(found[1:1])
    full = RK._code_finding_message(f.method, [f])
    @test occursin(huge, full)
    @test occursin(string(HugeInferredType), full)
    @test !occursin("summarized", full)
    for _ in 1:2
        e = try
            RK._report_type_stability(RK._UninferredValue[], [f], :error)
        catch err
            err
        end
        @test e isa TypeInstabilityError
        @test only(e.messages) == full
    end

    # UTF-8 boundaries and the exact message budget, including the guidance.
    for n in (511, 512, 513, 8191, 8192, 8193), s in ("x", "α", "🙂")
        summarized = Ref(false)
        text = RK._diagnostic_text(repeat(s, n), summarized)
        @test isvalid(text)
        @test ncodeunits(text) <= 512
        @test summarized[] == (ncodeunits(s) * n > 512)
    end
    summary = Ref(false)
    text = RK._diagnostic_text(HugeInferredType, summary)
    @test summary[]
    @test isvalid(text)
    @test ncodeunits(text) <= 512
end

@testset "value warnings summarize types and deduplicate by recipe scope" begin
    g = Graph()
    x, y = value!(g, :x, Int), value!(g, :y, Any)
    add!(g, x => y, identity)
    recipe = only(plan(g; have = (x,), want = (y,)).recipes)
    value(types, path = [:outer]) = RK._UninferredValue(path, recipe, y, types, Any)
    u = value(Any[HugeInferredType for _ in 1:20])
    message = RK._uninferred_value_warning(u)
    @test isvalid(message)
    @test ncodeunits(message) <= 8192
    @test occursin("`y` in the body of `outer`", message)
    @test occursin("16 input types summarized", message)
    @test occursin("return an incorrect gradient", message)
    @test occursin("TypeInstabilityError.messages", message)
    @test occursin(string(HugeInferredType), RK._uninferred_value_message(u))
    @test_logs (:warn, r"`outer`") (:warn, r"`other`") begin
        RK._report_type_stability([u], RK._CodeFinding[], :warn)
        RK._report_type_stability([value(Any[Int])], RK._CodeFinding[], :warn)
        RK._report_type_stability([value(Any[Int], [:other])], RK._CodeFinding[], :warn)
    end
    for _ in 1:2
        @test_throws TypeInstabilityError RK._report_type_stability([u], RK._CodeFinding[], :error)
    end
end

end # module TypeStabilityWarningTests
