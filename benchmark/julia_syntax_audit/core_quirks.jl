# `@kernel` statements whose Julia reading is not an operator table: a name the
# defining module binds itself, statement order, a name assigned twice, cells of
# `plate` and `@plate`, and a value read through a typed assignment.
#
#   julia --project=<env> benchmark/julia_syntax_audit/core_quirks.jl
#
# Each case prints what the function body gives when it runs as plain Julia and
# what the kernel gives.
module CoreQuirks
using ReactiveKernels, LinearAlgebra

module Shadowed
using ReactiveKernels
exp(x::Real) = 7.0 + x
sum(x::AbstractVector) = -1.0
plain(x) = exp(x)
plain_dotted(v) = exp.(v)
plain_sum(v) = sum(v)
const direct = @kernel direct(x::Float64) = begin
    y = exp(x)
    return y
end
const dotted = @kernel dotted(v::Vector{Float64}) = begin
    y = exp.(v)
    return y
end
const reduced = @kernel reduced(v::Vector{Float64}) = begin
    y = sum(v)
    return y
end
const in_cell = @kernel in_cell(v::Vector{Float64}) = begin
    y = plate(v) do vi
        exp(vi)
    end
    return y
end
end

_short(e) = first(replace(sprint(showerror, e), '\n' => ' '), 200)
function outcome(f)
    try
        v = Base.invokelatest(f)
        v isa NamedTuple && length(v) == 1 && (v = only(v))
        repr(v; context = :compact => true)
    catch e
        string(nameof(typeof(e)), ": ", _short(e))
    end
end

# A kernel defined from an expression, so that a refusal at definition is a row.
kernel(ex) = Core.eval(@__MODULE__, :(@kernel $ex))

const V = [0.5, 1.5, 2.5]
const W = [1.0, -2.0, 0.25]
const R = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]

# A tuple, not an array literal: inside square brackets `begin` and `end` are
# index keywords, and the cases hold `begin` blocks.
const CASES = (
    ("the module's own exp", () -> Shadowed.plain(1.0), () -> Shadowed.direct(1.0)),
    ("the module's own exp, dotted", () -> Shadowed.plain_dotted(V), () -> Shadowed.dotted(copy(V))),
    ("the module's own sum", () -> Shadowed.plain_sum(V), () -> Shadowed.reduced(copy(V))),
    ("the module's own exp in a plate cell", () -> map(Shadowed.exp, V), () -> Shadowed.in_cell(copy(V))),
    ("a name read before its statement",
        () -> (x -> begin
            b = Base.invokelatest(() -> error("UndefVarError: `a` not defined (Julia's reading)"))
        end)(1.0),
        () -> kernel(:(forward(x::Float64) = begin
            b = a + 1
            a = 2x
            return b
        end))(1.0)),
    ("a name assigned twice", () -> (x -> begin
            a = 2x
            a = a + 1
            a
        end)(1.0),
        () -> kernel(:(twice(x::Float64) = begin
            a = 2x
            a = a + 1
            return a
        end))(1.0)),
    ("a compound assignment", () -> (x -> begin
            a = 2x
            a += 1
            a
        end)(1.0),
        () -> kernel(:(compound(x::Float64) = begin
            a = 2x
            a += 1
            return a
        end))(1.0)),
    ("the last expression without return", () -> (x -> begin
            a = 2x
            b = a + 1
        end)(1.0),
        () -> kernel(:(implicit(x::Float64) = begin
            a = 2x
            b = a + 1
        end))(1.0)),
    ("plate cell: exp of a ragged row", () -> map(r -> exp(r), R),
        () -> kernel(:(cell_exp(R::Vector{Vector{Float64}}) = begin
            y = plate(R) do r
                exp(r)
            end
            return y
        end))(deepcopy(R))),
    ("plate cell: row plus a number", () -> map(r -> r + 1.0, R),
        () -> kernel(:(cell_plus(R::Vector{Vector{Float64}}) = begin
            y = plate(R) do r
                r + 1.0
            end
            return y
        end))(deepcopy(R))),
    ("plate cell: row times row", () -> map(r -> r * r, R),
        () -> kernel(:(cell_times(R::Vector{Vector{Float64}}) = begin
            y = plate(R) do r
                r * r
            end
            return y
        end))(deepcopy(R))),
    ("plate cell: sum of a dotted row", () -> map(r -> sum(exp.(r) .+ 1.0), R),
        () -> kernel(:(cell_dotted(R::Vector{Vector{Float64}}) = begin
            y = plate(R) do r
                sum(exp.(r) .+ 1.0)
            end
            return y
        end))(deepcopy(R))),
    ("plate over two vectors of unequal length", () -> map((a, b) -> a * b, V, [1.0, 2.0]),
        () -> kernel(:(cell_unequal(v::Vector{Float64}, w::Vector{Float64}) = begin
            y = plate(v, w) do a, b
                a * b
            end
            return y
        end))(copy(V), [1.0, 2.0])),
    ("plate over a vector and a one-element vector", () -> broadcast((a, b) -> a * b, V, [2.0]),
        () -> kernel(:(cell_single(v::Vector{Float64}, w::Vector{Float64}) = begin
            y = plate(v, w) do a, b
                a * b
            end
            return y
        end))(copy(V), [2.0])),
    ("plate over a vector and a number", () -> broadcast((a, b) -> a * b, V, 2.0),
        () -> kernel(:(cell_number(v::Vector{Float64}, s::Float64) = begin
            y = plate(v, s) do a, b
                a * b
            end
            return y
        end))(copy(V), 2.0)),
    ("@plate loop: scalar cells", () -> [V[i] * W[i] for i in eachindex(V)],
        () -> kernel(:(loop_scalar(v::Vector{Float64}, w::Vector{Float64}) = begin
            @plate for i in eachindex(v)
                r[i] = v[i] * w[i]
            end
            return r
        end))(copy(V), copy(W))),
    ("@plate loop: exp of a ragged row", () -> [exp(R[i]) for i in eachindex(R)],
        () -> kernel(:(loop_exp(R::Vector{Vector{Float64}}) = begin
            @plate for i in eachindex(R)
                r[i] = exp(R[i])
            end
            return r
        end))(deepcopy(R))),
    ("@plate loop: row plus a number", () -> [R[i] + 1.0 for i in eachindex(R)],
        () -> kernel(:(loop_plus(R::Vector{Vector{Float64}}) = begin
            @plate for i in eachindex(R)
                r[i] = R[i] + 1.0
            end
            return r
        end))(deepcopy(R))),
    ("@plate loop: an index past the end", () -> [V[i + 1] for i in eachindex(V)],
        () -> kernel(:(loop_bounds(v::Vector{Float64}) = begin
            @plate for i in eachindex(v)
                r[i] = v[i + 1]
            end
            return r
        end))(copy(V))),
    ("typed assignment converts", () -> (n -> begin
            y::Float64 = n
            y
        end)(3),
        () -> kernel(:(typed(n::Int) = begin
            y::Float64 = n
            return y
        end))(3)),
    ("integer division stays an integer", () -> (n -> n ÷ 2)(3),
        () -> kernel(:(intdiv(n::Int) = begin
            y = n ÷ 2
            return y
        end))(3)),
    ("integer overflow wraps", () -> (n -> n * typemax(Int))(3),
        () -> kernel(:(overflow(n::Int) = begin
            y = n * typemax(Int)
            return y
        end))(3)),
    ("a negative integer power of an integer variable", () -> (n -> (k = -1; n^k))(3),
        () -> kernel(:(negpow(n::Int, k::Int) = begin
            y = n ^ k
            return y
        end))(3, -1)),
    ("short-circuit && with a number", () -> (x -> x > 0 && x)(1.5),
        () -> kernel(:(andand(x::Float64) = begin
            y = x > 0 && x
            return y
        end))(1.5)),
    ("if without else", () -> (x -> if x < 0
            1.0
        end)(1.5),
        () -> kernel(:(ifonly(x::Float64) = begin
            y = if x < 0
                1.0
            end
            return y
        end))(1.5)),
    # Bodies inside a statement: a branch arm, a plate cell, a scan step and
    # an endpoint method, each with a name assigned twice.
    ("a name assigned twice in a branch arm", () -> (x -> begin
            y = if x > 0
                t = 2x
                t = t + 1
                t
            else
                0.0
            end
            y
        end)(1.0),
        () -> kernel(:(arm_twice(x::Float64) = begin
            y = if x > 0
                t = 2x
                t = t + 1
                t
            else
                0.0
            end
            return y
        end))(1.0)),
    ("a name assigned twice in a plate cell", () -> map(v -> begin
            t = 2v
            t = t + 1
            t
        end, V),
        () -> kernel(:(cell_twice(v::Vector{Float64}) = begin
            y = plate(v) do vi
                t = 2vi
                t = t + 1
                t
            end
            return y
        end))(copy(V))),
    ("a name assigned twice in a scan step", () -> (v -> begin
            acc = 0.0
            out = Float64[]
            for vi in v
                t = acc + vi
                t = 2t
                acc = t
                push!(out, t)
            end
            out
        end)(V),
        () -> kernel(:(step_twice(v::Vector{Float64}) = begin
            y = scan(v; init = 0.0) do acc, vi
                t = acc + vi
                t = 2t
                (t, t)
            end
            return y
        end))(copy(V))),
    ("a name assigned twice in an endpoint body", () -> (x -> begin
            t = 2x
            t = t + 1
            t
        end)(1.0),
        () -> begin
            k = kernel(:(endpoint_twice(s::Float64) = begin
                f(x::Float64)::Float64 = begin
                    t = s * x
                    t = t + 1
                    t
                end
            end))
            Base.invokelatest(prepare(k.f), 2.0, 1.0)
        end),
)

function main()
    for (label, julia, rk) in CASES
        a, b = outcome(julia), outcome(rk)
        println(a == b ? "same       " : "CHECK      ", label, "\n    julia:  ", a, "\n    kernel: ", b)
    end
end
end

CoreQuirks.main()
