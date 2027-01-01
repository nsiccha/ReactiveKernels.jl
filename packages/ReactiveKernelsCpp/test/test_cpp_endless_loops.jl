module CppEndlessLoopTests

# The body of a `while true` loop runs at least once, and only a `break` leads to
# the code after the loop. So a local of a scope around the loop that every path
# to a `break` assigns has a value after it, as after a conditional whose
# completing arms all assign it. cpp_source declares it before the loop. Where a
# path reaches a `break` without assigning it, a read after the loop refuses,
# since Julia raises UndefVarError there unless an earlier round assigned it.

using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels.Procedures: Procedure, Call, Assign, Literal, Step, interpret, peeled_repeat
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel number(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        y = x
        while true
            part = 2 * y
            y = part + 1
            n > i || break
            i += 1
        end
        part + y
    end
end
# The value read is the array of the last round; each round makes three.
@kernel vector(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        y = v .* x
        while true
            part = 2 .* y
            y = part .+ i
            n > i || break
            i += 1
        end
        sum(part) + 3 * sum(y) + length(part)
    end
end
# The body writes into its own array before it ends.
@kernel written(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        while true
            part = v .* i
            part[1] = x
            i < n || break
            i += 1
        end
        other = part .+ 1
        sum(part) + 2 * sum(other)
    end
end
@kernel two_breaks(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part, other
        i = 0
        while true
            i += 1
            part = x * i
            if part > 4
                other = -1.0
                break
            end
            other = part + 1
            i >= n && break
        end
        part + 10 * other
    end
end
# Every arm that reaches the `break` assigns the local, and one arm goes on.
@kernel arms_then_break(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 0
        while true
            i += 1
            if i < n
                continue
            elseif x > 1
                part = v .+ x
            else
                part = v .* 2
            end
            break
        end
        sum(part) + i
    end
end
@kernel nested(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part, inner
        i = 1
        total = 0.0
        while true
            j = 1
            while true
                inner = v .* (i + j)
                j < 2 || break
                j += 1
            end
            part = sum(inner) + x
            total += part
            i < n || break
            i += 1
        end
        total + part + sum(inner)
    end
end
# The loop stands in the arms of a conditional, which defines the local.
@kernel in_an_arm(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        if n > 0
            i = 1
            while true
                part = v .* i
                i < n || break
                i += 1
            end
        else
            part = v .- x
        end
        sum(part)
    end
end
# A `break` of the loops inside does not leave the outer one.
@kernel inner_breaks(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        seen = 0.0
        while true
            for k in 1:3
                k > i && break
                seen += k
            end
            for w in (x, 2.0, 3.0)
                w > 2 && break
                seen += w
            end
            while seen < 0
                break
            end
            part = seen * i
            i < n || break
            i += 1
        end
        part + seen
    end
end
# The name is the loop's own where no scope around it has it.
@kernel own_name(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        total = 0.0
        i = 1
        while true
            own = x * i
            total += own
            i < n || break
            i += 1
        end
        own = 5.0
        total + own
    end
end
@kernel whole_value(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        while true
            part = x + i
            i < n || break
            i += 1
        end
        part
    end
end
# No round returns to the code after the loop without a value, for one round raises.
@kernel raising(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 1
        while true
            if i == 3
                throw(DomainError(x, "three rounds"))
            end
            part = v[i]
            i < n || break
            i += 1
        end
        part
    end
end

const RUN = (; number, vector, written, two_breaks, arms_then_break, nested, in_an_arm, inner_breaks,
             own_name, whole_value, raising)
const CASES = [(; x, n, v = [1.5, -2.0, 0.25]) for x in (0.5, 1.75) for n in (0, 1, 2, 5)]

# A `break` may come before the assignment.
@kernel after_break(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 0
        while true
            i += 1
            i > n && break
            part = x * i
        end
        part
    end
end
@kernel under_condition(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 0
        while true
            i += 1
            if x > 1
                part = x * i
            end
            i < n || break
        end
        part + 1
    end
end
# A loop with a condition may run no round.
@kernel with_condition(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        i = 0
        while i < n
            i += 1
            part = x * i
        end
        part + 1
    end
end
@kernel two_types(x::Float64, n::Int64, v::Vector{Float64}) = begin
    result = begin
        local part
        while true
            if n > 2
                part = n
                break
            end
            part = x
            break
        end
        part + 1
    end
end

refusal(spec, runtime) = try
    cpp_source(spec; want = :result, runtime)
    ""
catch err
    err isa CppEmissionError || rethrow()
    sprint(showerror, err)
end

@testset "A local that a `while true` loop assigns, $runtime" for runtime in (:portable, :exceptions)
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to run the emitted functions"
    else
        outcomes = cpp_outcomes(pairs(RUN), CASES; runtime)
        for (name, spec) in pairs(RUN)
            julia = prepare(plan(spec; have = (:x, :n, :v), want = :result))
            @test (name => outcomes[name]) ==
                (name => [native_outcome(julia, (case.x, case.n, case.v)) for case in CASES])
        end
    end
end

@testset "The declaration stands before the loop" begin
    source = cpp_source(number; want = :result, runtime = :portable)
    declared = match(r"double (rk_\w*part\w*)\{\};", source)
    @test declared !== nothing
    loop = findnext("while (", source, declared.offset)
    @test loop !== nothing && findnext("$(declared[1]) = ", source, last(loop)) !== nothing
    @test !occursin("auto $(declared[1]) ", source)
    @test count("$(declared[1]) = ", source) == 1
end

@testset "A local that may have no value is refused, $runtime" for runtime in (:portable, :exceptions)
    @test occursin("can reach a `break` before it assigns it", refusal(after_break, runtime))
    @test occursin("can reach a `break` before it assigns it", refusal(under_condition, runtime))
    @test occursin("read before assignment", refusal(with_condition, runtime))
    @test occursin("different types", refusal(two_types, runtime))
    # What Julia does where the local has no value.
    @test_throws UndefVarError prepare(after_break; want = :result)(0.5, 0, [1.0])
    @test_throws UndefVarError prepare(under_condition; want = :result)(0.5, 1, [1.0])
end

# A procedure prints this loop for a count that only its rounds need positive.
@kernel density(q) = begin
    value = -sum(abs2, q) / 2
    gradient = -q
end
@kernel move(q, g, h) = begin
    result = q .+ h .* g
end
const TARGET = ReactiveKernels.KernelCallee(density; have = (:q,), want = (:value, :gradient))
const MOVE = ReactiveKernels.KernelCallee(move; have = (:q, :g, :h), want = (:result,))
function rounds(name, output; body, finish, empty)
    V = Vector{Float64}
    Procedure(name; inputs = [:q => V, :g => V, :h => Float64, :n => Int], outputs = output,
        body = peeled_repeat(:n; body, finish, empty, captured = :captured, positive = :any))
end
const PROCEDURES = (
    rounds(:number_rounds, :value; body = [Call(:q, MOVE, (:q, :g, :h)), Call((:part, :g), TARGET, :q)],
        finish = [Assign(:value, :part)], empty = [Literal(:value, -1.0)]),
    rounds(:output_rounds, :part; body = [Call(:q, MOVE, (:q, :g, :h)), Call((:part, :g), TARGET, :q)],
        finish = Step[], empty = [Literal(:part, -1.0)]),
    rounds(:vector_rounds, :value; body = [Call((:part, :g2), TARGET, :q), Call(:q, MOVE, (:q, :g2, :h))],
        finish = [Call(:q, MOVE, (:q, :g2, :h)), Call((:value, :g3), TARGET, :q)], empty = [Literal(:value, -1.0)]),
)

@testset "Rounds of a procedure that read what a round made" begin
    specs = [p.name => KernelSpec(p) for p in PROCEDURES]
    cases = [(; q = [1.0, 2.0], g = [0.5, -0.5], h = 0.1, n) for n in (0, 1, 2, 4)]
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to run the emitted functions"
    else
        outcomes = cpp_outcomes(specs, cases; runtime = :portable)
        for p in PROCEDURES
            expected = [interpret(p, copy(c.q), copy(c.g), c.h, c.n) for c in cases]
            @test first.(outcomes[p.name]) == zeros(Int, length(cases))
            @test last.(outcomes[p.name]) ≈ expected
        end
    end
end

end
