module JAXScanFixedWorkTests
# Work of a scan step that reads neither the carry, the element nor the history, such
# as the gather in `mu[rows][t]`. The module repeated it at every step; it runs once
# before the scan now, and not at all for a scan of no steps.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const I = Vector{Int}
const M = Matrix{Float64}
const CASES = NamedTuple[]
case(name, kernel, args; have, data, want = :total, grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

@kernel gathered(z::V, rows::I, steps::I, phi::Float64) = begin
    mu = exp.(z)
    path = scan(steps; init = 0.0) do carry, t
        next = phi * carry + mu[rows][t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel product(b::V, X::M, steps::I) = begin
    path = scan(steps; init = 1.0) do carry, t
        eta = X * b
        next = tanh(carry + eta[t]) + sum(b)
        (next, next * carry)
    end
    total = sum(path)
    return total
end
@kernel branch(b::V, steps::I, flag::Bool) = begin
    path = scan(steps; init = 1.0) do carry, t
        shift = flag ? log(b[1]) : b[2]
        next = carry * shift + b[t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel two_results(b::V, steps::I) = begin
    path = scan(steps; init = 1.0) do carry, t
        top = maximum(b)
        next = carry / top + b[t]
        (next, (; next, scaled = next * top))
    end
    total = sum(p.next * p.scaled for p in path)
    return total
end
@kernel remembered(b::V, steps::I, seeds::V) = begin
    path = scan(steps; init = 1.0, history = seeds) do carry, t, past
        weights = exp.(b)
        next = weights[2] * past[t] + carry * weights[1]
        (next, next)
    end
    total = sum(path)
    return total
end
# The check of a call's argument types names `x`, which each step has its own of.
@kernel scaled_sum(b::V, x::Float64) = begin
    s = sum(b)
    r = s * x
end
@kernel called(b::V, xs::V) = begin
    path = scan(xs; init = 0.0) do carry, x
        next = 0.5 * carry + scaled_sum(b, x)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel in_a_plate(b::V, starts::V, steps::I) = begin
    ends = plate(starts, Ref(steps), Ref(b)) do s, ts, b
        path = scan(ts; init = s) do carry, t
            next = 0.5 * carry + (s .* b)[t]
            (next, next)
        end
        sum(path)
    end
    total = sum(ends)
    return total
end
@kernel by_subject(b::V, subjects::Vector{I}) = begin
    ends = plate(subjects, Ref(b)) do ts, b
        path = scan(ts; init = 0.0) do carry, t
            next = 0.5 * carry + sqrt.(b)[t]
            (next, next)
        end
        sum(path)
    end
    total = sum(ends)
    return total
end

const Z = [0.1, -0.4, 0.3, 0.2, -0.1]
const B = [0.7, 0.4, 1.3]
let have = (:z, :rows, :steps, :phi), data = (:rows, :steps, :phi)
    case("a gather", gathered, (Z, [5, 3, 1, 2], [1, 2, 3, 4, 1], 0.5); have, data)
    case("a gather, one step", gathered, (Z, [5, 3, 1, 2], [4], 0.5); have, data)
    case("a gather past the end", gathered, (Z, [5, 6], [1, 1], 0.5); have, data)
    # No step reads the gather, so its index out of range raises nothing.
    case("a gather past the end, no steps", gathered, (Z, [5, 6], Int[], 0.5); have, data)
    case("no entries, no steps", gathered, (Float64[], Int[], Int[], 0.5); have, data, grad = false)
    case("a position past the gather", gathered, (Z, [5, 3], [1, 3], 0.5); have, data)
end
let X = [0.2 0.1 0.5; -0.3 0.8 0.1; 0.4 -0.2 0.9; 1.0 0.3 -0.6], have = (:b, :X, :steps), data = (:X, :steps)
    case("a product", product, (B, X, [1, 2, 3, 4]); have, data)
    case("a product of other sizes", product, ([B; 1.0], X, [1, 2]); have, data)
    case("a product of other sizes, no steps", product, ([B; 1.0], X, Int[]); have, data)
end
for flag in (true, false), b in (B, [-0.5, 0.4, 1.3])
    case("a branch, $flag at $(b[1])", branch, (b, [3, 1, 2], flag); have = (:b, :steps, :flag), data = (:steps, :flag))
end
case("two results", two_results, (B, [1, 2, 3]); have = (:b, :steps), data = (:steps,))
case("a history", remembered, (B, [1, 2, 3, 1], [0.3, 0.6]); have = (:b, :steps, :seeds), data = (:steps, :seeds))
case("a history, no steps", remembered, (B, Int[], [0.3, 0.6]); have = (:b, :steps, :seeds), data = (:steps, :seeds))
case("a called kernel", called, (B, [1.5, -0.5, 2.0]); have = (:b, :xs), data = (:xs,))
case("a called kernel, no steps", called, (B, Float64[]); have = (:b, :xs), data = (:xs,))
case("in a plate", in_a_plate, (B, [0.5, 1.0], [2, 1, 3]); have = (:b, :starts, :steps), data = (:starts, :steps))
case("by subject", by_subject, (B, [[1, 2], [3], [2, 3, 1]]); have = (:b, :subjects), data = (:subjects,))
# A subject without steps takes no root of zero, whose derivative is infinite.
case("by subject, one without steps", by_subject, (B, [[1, 2], Int[], [2, 3, 1]]); have = (:b, :subjects), data = (:subjects,))
case("by subject, no steps at all", by_subject, ([0.0, 1.0], [Int[], Int[]]); have = (:b, :subjects), data = (:subjects,), grad = [0.0, 0.0])

@testset "fixed work of a scan gives Julia's results" begin
    rk_jax_test_cases(CASES)
end

# The code of the scan's step, up to its `return`.
step_code(k, have, data) = begin
    text = jax_source(k; have, want = :total, data).text
    m = match(r"(?ms)^( *)def path_step\(.*?^\1    return [^\n]*", text)
    m.match, text[1:prevind(text, m.offset)]
end
@testset "fixed work of a scan stands before its step" begin
    for (k, have, data, code) in ((gathered, (:z, :rows, :steps, :phi), (:rows, :steps, :phi), "rows"),
                                  (product, (:b, :X, :steps), (:X, :steps), "X @ b"),
                                  (remembered, (:b, :steps, :seeds), (:steps, :seeds), "jnp.exp(b)"),
                                  (called, (:b, :xs), (:xs,), "jnp.sum("))
        step, before = step_code(k, have, data)
        @test !occursin(code, step)
        @test occursin(code, before)
    end
end

end
