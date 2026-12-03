module SharedCallAuditTests
using ReactiveKernels, Test

module Defaults
const scale = Ref{Any}(2.0)
const calls = Ref(0)
@noinline function hidden(x)
    calls[] += 1
    (scale[] * x)::Float64
end
@noinline concrete(x) = 2.0 * x
unstable!(d, x) = get!(() -> hidden(x), d, 1)
stable!(d, x) = get!(() -> concrete(x), d, 1)
eager!(d, x) = get!(d, 1, x)
struct Value
    x::Float64
end
Value() = Value(hidden(1.0))
constructed!(d) = get!(Value, d, 1)
end

@testset "dictionary defaults obey the selected code-audit scope" begin
    audit(f, args, level) = ReactiveKernels._code_findings(f, args;
        recurse = ReactiveKernels._code_recursion(Val(level)))
    args = (Dict{Int,Float64}, Float64)
    for level in (:rk, :all)
        @test isempty(audit(Defaults.stable!, args, level))
        @test isempty(audit(Defaults.eager!, args, level))
    end
    @test isempty(audit(Defaults.unstable!, args, :rk))
    found = audit(Defaults.unstable!, args, :all)
    @test any(f -> f.kind === :dynamic && occursin("hidden", f.method), found)
    @test any(f -> any(c -> occursin("invoke get!", c.statement), f.calls), found)
    found = audit(Defaults.constructed!, (Dict{Int,Defaults.Value},), :all)
    @test any(f -> f.kind === :dynamic && occursin("hidden", f.method), found)
    @test Defaults.calls[] == 0 # Inference must not execute either default.
end

@noinline twice(x::Vector{Float64}) = 2 .* x
@noinline hidden_cell(x::Vector{Float64}) = Defaults.hidden(sum(x))

# The reduced second prefix uses a serial shared table, even when the first
# prefix is scheduled. Both get! callbacks must be followed to reach the client.
@kernel serial_prefix(position::Float64, data::Vector{Vector{Float64}}) = begin
    doubled = plate(data) do x
        twice(x)
    end
    sums = plate(data) do x
        hidden_cell(x)
    end
    result = position * (sum(sum.(doubled)) + sum(sums))
end

@testset "serial shared cells retain client type-stability diagnostics" begin
    @test_throws TypeInstabilityError prepare(serial_prefix;
        type_stability = :error, type_stability_level = :all)
    scalar = prepare(serial_prefix; type_stability_level = :values)
    schedule = NativeScheduling(chunk_size=2, workers=2)
    reader(mode, level) = ReactiveKernels._with_type_stability(mode, level) do
        vectorize(scalar; batched=:position, schedule)
    end
    error = try
        reader(:error, :all)
        nothing
    catch e
        e
    end
    @test error isa TypeInstabilityError
    message = error isa TypeInstabilityError ? join(error.messages, "\n") : ""
    @test occursin("hidden", message)
    @test occursin("invoke get!", message)
    @test occursin("is a call dispatched at run time", message)
    @test Defaults.calls[] == 0
    warned = @test_logs (:warn, r"hidden.*"s) reader(:warn, :all)
    data = [[1.0, 2.0], [1.0, 2.0], [3.0]]
    positions = [1.0, 2.0]
    expected = positions .* (4 * sum(sum, data))
    @test warned(positions, data) == expected
    for level in (:rk, :values)
        @test reader(:error, level)(positions, data) == expected
    end
end
end
