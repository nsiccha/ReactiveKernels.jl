# A copy without Enzyme: the package's own kernel stands in for it.
module NoEnzyme
using ReactiveKernels, ReactiveKernelsDerivatives
AutoEnzyme(xs...; ks...) = nothing
function stand_in(kernel, way = nothing; active, want = nothing, ks...)
    ours = gradient_kernel(kernel; active, want)
    (args...) -> prepare(ours)(args...)
end
module Compiler; struct IllegalTypeAnalysisException <: Exception end; end
end
# Functions of the author's that write into an array they are given, `f!(x, q)` (`src/author_writes.jl`):
# each call as a kernel of its own, against plain Julia, differences and Enzyme.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
import MutatingFunctions; const Enzyme = Main.NoEnzyme
const AutoEnzyme = Main.NoEnzyme.AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :lines_in) || include("lines.jl")

module AuthorWrites
using ReactiveKernels
const SHIFT = 0.25
# Its names `m`, `s` and `i` are its own.
@traceable function shares!(out, x)
    m = 1.0
    for i in eachindex(x)
        m = max(m, x[i])
    end
    for i in eachindex(x)
        out[i] = exp(x[i] - m)
    end
    s = 1.0 + sum(out)
    for i in eachindex(out)
        out[i] /= s
    end
    return out
end
@traceable function step!(x, a, i)
    for k in 1:length(x)
        x[k] = x[k] * a + SHIFT * i
    end
    nothing
end
@traceable function with_each!(g, x, y)
    for i in eachindex(x)
        x[i] = g(y[i])
    end
    x
end
@traceable function rebinds!(x, y)
    y = y .* 2
    x .= y
    x
end
# Without `@traceable`, read from Julia's lowered code.
plain!(x, y) = (x .= exp.(y) .+ SHIFT; x)
twice!(x, y) = (plain!(x, y); x .*= 2; x)
default!(x, y, a = 2.0) = (x .= a .* y; x)
keyword!(x, y; a = 2.0) = (x .= a .* y; x)
same_type!(x::AbstractVector{T}, y::AbstractVector{T}) where {T<:Real} = (x .= 2 .* y; x)
total!(x, y) = (x[1] = sum(y); x)
part!(x, y) = (x[1:2] .= y[2:3] .^ 2; @views x[3:3] .= y[1:1] .* 2; x)
first!(x, v) = (x[1] = v; x)
sum_of_two(q) = (z = q[1:2]; x = q[1:2]; x[1] = q[3]; sum(z .* q[2]) + x[1])
named!(x, y) = (t = (a = y[1], b = y[2]); x[1] = t.a * t.b; x)

# The names of another module mean what they mean there.
module Elsewhere
using ReactiveKernels
const SHIFT = 10.0
+(a, b) = Base.:+(a, b, 100.0)
⊕(a, b) = a * b
scale(v) = 3 * v
@traceable function far!(x, y)
    sum = 0.0
    for i in eachindex(x)
        t::Float64 = Base.:+(scale(y[i]), SHIFT)
        x[i] = t
        sum = Base.:+(sum, t)
    end
    w = zeros(Float64, length(x))
    w .= x ./ Base.:+(sum, 1.0)
    x .= w
    x
end
own_plus!(x, y) = (x[1] = y[1] + y[2]; x)
own_sum!(x, y) = (x[1] = y[1] ⊕ y[2]; x)
own_update!(x, y) = (x[1] = y[1]; x[1] += y[2]; x)
own_dots!(x, y) = (x .= y .+ y; x)
own_update_of_all!(x, y) = (x .= y; x .+= y; x)
@traceable marked_update_of_all!(x, y) = (x .= y; x .+= y; x)
@kernel updates_in_a_kernel(q::Vector{Float64}) = begin
    lp::Float64 = (s = 0.0; s += q[1]; s)
end
@kernel updates_all_in_a_kernel(q::Vector{Float64}) = begin
    lp::Float64 = (x = zeros(length(q)); x .+= q; x[1])
end
@traceable updates(y) = (s = 0.0; s += y[1]; s)
@kernel calls_an_update(q::Vector{Float64}) = begin
    lp::Float64 = updates(q)
end
@traceable updates_all(y) = (x = zeros(length(y)); x .+= y; x[1])
@traceable updates_a_part(y) = (x = zeros(length(y)); x[1:1] .+= y[1:1]; x[1])
undefined!(x, y) = (x[1] = y[1] * lost; x)
end
⊕(a, b) = a / b

# `RATE` is the constant, but in the loop and in the generator.
const RATE = 7.0
@traceable function own_in_a_loop!(x, y)
    for i in eachindex(x)
        RATE = y[i] * 2
        x[i] = RATE
    end
    x .= x .* RATE
    x
end
@traceable function own_in_an_inner_loop!(x, y)
    for i in eachindex(x)
        a = RATE
        for k in 1:2
            RATE = y[i] * k
            a = a + RATE
        end
        x[i] = a
    end
    x
end
@traceable own_in_a_filter!(x, y) = (x .= y .* sum([RATE for RATE in RATE:9.0 if RATE > 0]); x)
@traceable function triangle!(x, y)
    for i in eachindex(x), j in i:length(y)
        x[i] += y[j]
    end
    x
end
@traceable function declared_in_a_loop!(x, y)
    for i in eachindex(x)
        local RATE
        for k in 1:2
            RATE = y[i] * k
        end
        x[i] = RATE
    end
    x
end
@traceable own_in_a_generator!(x, y) = (x .= y .* sum(RATE * 2 for RATE in y) .+ RATE; x)
@traceable own_everywhere!(x, y) = (RATE = sum(y); for i in eachindex(x); RATE = RATE + y[i]; x[i] = RATE; end; x .*= RATE; x)
# `identity.(x)` is a copy, and `x .= y` has an `identity` in Julia's lowered code.
copies!(x, y) = (x .= y; z = identity.(x); z[1] = 9.0; x .= z .* x .* y; x)
@traceable shifted!(x, y) = (x .= y .+ SHIFT; x)
doubled!(x, y) = (x .= 2 .* y; x)
# What a kernel has closed over: a value and a function with the names of global ones.
function kernel_with(SHIFT)
    @kernel closed_over_a_value(q::Vector{Float64}, y::Vector{Float64}) = begin
        lp::Float64 = (x = zeros(length(q)); shifted!(x, q); sum(x .* q) * SHIFT)
    end
end
function kernel_with_function(shifted!)
    @kernel closed_over_a_function(q::Vector{Float64}, y::Vector{Float64}) = begin
        lp::Float64 = (x = zeros(length(q)); shifted!(x, q); sum(x .* q))
    end
end

branch!(x, y) = (if y[1] > 0; x[1] = y[2]; else; x[2] = y[1]; end; x)
many!(x, ys...) = (x .= ys[1]; x)
typed!(x::Vector{T}, y) where {T} = (x .= T(2) .* y; x)
two!(x, y::Vector{Float64}) = (x .= y; x)
two!(x, y::Float64) = (x .= y; x)
only_floats!(x::Vector{Float64}, a::Float64) = (x .= a; x)
typed_length!(x::Vector{T}, y) where {T} = (x .= y .* (T === Float64 ? 2.0 : 3.0); x)
@traceable function early!(x, y)
    length(y) == 0 && return x
    x .= y
    x
end
@traceable function in_an_arm!(x, y)
    if sum(y) > 0
        x .= y
        return x
    end
    x .= 2 .* y
    x
end
# `@traceable` takes no `return` out of a loop.
function in_a_loop!(x, y)
    for i in eachindex(y)
        y[i] < 0 && return x
        x[i] = y[i]
    end
    x
end
@traceable function calls_itself!(x, n)
    n == 0 && return x
    calls_itself!(x, n - 1)
end

made(lines) = parentmodule(@__MODULE__).lines_in(@__MODULE__, lines)
# For vectors `q` and `y` of any length.
const ANY_LENGTH = made(split("""
    begin; x = zeros(length(q)); shares!(x, q); sum(x .* y); end
    begin; x = zeros(length(q)); sum(shares!(x, q) .* y); end
    begin; x = zeros(length(q)); s = 2.0; m = sum(q); i = 3.0; shares!(x, q); s * m * i * sum(x); end
    begin; x = zeros(length(q)); shares!(x, q); shares!(x, x .* y); sum(x); end
    begin; x = copy(q); step!(x, sum(q), 2); sum(x .* y); end
    begin; x = copy(q); for i in 1:3; step!(x, sum(q), i); end; sum(x .* y); end
    begin; x = copy(q); a = sum(q); step!(x, a, 1); a = sum(y); step!(x, a, 1); sum(x) * a; end
    begin; x = copy(q); max(sum(x), sum(step!(x, 2.0, 1) === nothing ? x : q)); end
    begin; x = zeros(length(q)); with_each!(sin, x, q); sum(x .* y); end
    begin; x = zeros(length(q)); with_each!(v -> v^2 * sum(y), x, q); sum(x .* q); end
    begin; x = zeros(length(q)); with_each!(x, q) do v; v^2 * sum(y); end; sum(x .* q); end
    begin; x = zeros(length(q)); g = abs2; with_each!(g, x, q); sum(x .* q); end
    begin; x = zeros(length(q)); rebinds!(x, q); sum(x .* q); end
    begin; x = zeros(length(q)); plain!(x, sin.(q)); sum(x .* y); end
    begin; x = zeros(length(q)); AuthorWrites.plain!(x, q); sum(x .* y); end
    begin; x = zeros(length(q)); twice!(x, q); sum(x .* y); end
    begin; x = zeros(length(q)); default!(x, q); default!(x, x .* y, sum(q)); sum(x .* q); end
    begin; x = zeros(length(q)); keyword!(x, q); sum(x .* q); end
    begin; x = zeros(length(q)); same_type!(x, q); sum(x .* q); end
    begin; x = zeros(length(q)); early!(x, q); sum(x .* q); end
    begin; x = zeros(length(q)); v = early!(x, q); sum(x) * 2; end
    begin; x = zeros(length(q)); sum(in_an_arm!(x, q) .* y); end
    begin; x = zeros(length(q)); in_an_arm!(x, y .- q); sum(x .* y); end
    begin; x = zeros(length(q)); own_everywhere!(x, q); sum(x .* y); end
    begin; x = zeros(length(q)); triangle!(x, q); sum(x .* y); end
    begin; X = zeros(2, 2); plain!(X, 2.0); sum(X) * sum(q); end
    begin; sum = q .* 2; x = zeros(length(q)); Elsewhere.far!(x, q); (x .* sum)' * y; end
    begin; exp = y .* 2; x = zeros(length(q)); plain!(x, q); sum(x .* exp); end
    begin; SHIFT = sum(y); x = zeros(length(q)); step!(x, SHIFT, 2); sum(x .* q) * SHIFT; end
    sum(let x = zeros(length(q)); plain!(x, q); x; end)""", '\n'; keepempty = false))
# For three entries.
const THREE = made(split("""
    begin; x = zeros(3); total!(x, q); total!(x, x); sum(x .* q); end
    begin; x = zeros(3); for a in y; total!(x, q .* a); x[2] += x[1]; end; sum(x .* q); end
    begin; x = copy(q); (x[1] + total!(x, q)[1]) * x[1]; end
    begin; x = copy(q); a = x[1]; total!(x, q); a * x[1]; end
    begin; x = copy(q); step!(x, x[1], 1); sum(x); end
    begin; x = zeros(3); i = 2; k = 3; step!(x, q[i], k); shares!(x, q); step!(x, q[k], i); sum(x); end
    begin; x = zeros(3); part!(x, q); sum(x .* q); end
    begin; z = q[1:2]; x = q[1:2]; first!(x, q[3]); sum(z .* q[2]) + x[1]; end
    sum_of_two(q)
    begin; x = copy(q); for k in 1:2; x = x .* q; end; x = copy(x); part!(x, q); x[1] * x[2] + sum(x .* q); end
    begin; x = zeros(3); named!(x, q); sum(x .* q); end
    q[1] > 0 ? (x = zeros(3); plain!(x, q); sum(x .* y)) : q[2]
    begin; x = zeros(3); Elsewhere.own_plus!(x, q); x[1] * q[3]; end
    begin; x = zeros(3); Elsewhere.own_sum!(x, q); x[1] * q[3]; end
    begin; x = zeros(3); Elsewhere.own_update!(x, q); x[1] * q[3]; end
    begin; x = zeros(3); Elsewhere.own_dots!(x, q); x[1] * q[3]; end
    begin; x = zeros(3); Elsewhere.own_update_of_all!(x, q); x[1] * q[3]; end
    begin; x = zeros(3); copies!(x, q); sum(x .* q); end""", '\n'; keepempty = false))
end

@testset "a function of the author's writes: $line" for (line, kernel, plain) in [AuthorWrites.ANY_LENGTH; AuthorWrites.THREE]
    inputs = [([0.5, -0.8, 1.5], [1.1, 0.4, -0.6])]
    any(l -> l[1] == line, AuthorWrites.THREE) || append!(inputs, [(Float64[], Float64[]), ([0.7], [-1.2])])
    check_line((line, kernel, plain), inputs)
end
# A call by value would lose the slope of what is written. So one that cannot be written out is refused.
@testset "a function of the author's writes: refused, $line" for (line, reason) in (
        "branch!(x, q)" => "a write into an array inside a branch",
        "many!(x, q)" => "it takes any number of operands",
        "typed!(x, q)" => "it computes with a type parameter of its own",
        "typed_length!(x, q)" => "it computes with a type parameter of its own",
        "two!(x, q)" => "it has 2 methods for 2 operands",
        "only_floats!(x, 1)" => "for which it has no method",
        "in_a_loop!(x, q)" => "loop",
        "calls_itself!(x, 2)" => "a function that cannot be written out, such as itself",
        # Its own name, never the global one: nothing gives it a value before the inner loop.
        "declared_in_a_loop!(x, q)" => "is read before it is set",
        "own_in_a_loop!(x, q)" => "it reads a global `RATE` and has a name of its own like it",
        "own_in_an_inner_loop!(x, q)" => "it reads a global `RATE` and has a name of its own like it",
        "own_in_a_filter!(x, q)" => "it reads a global `RATE` and has a name of its own like it",
        "own_in_a_generator!(x, q)" => "it reads a global `RATE` and has a name of its own like it",
        "Elsewhere.marked_update_of_all!(x, q)" => "`+` is not defined in",
        "x[1] = Elsewhere.updates_all(q)" => "where `+` is not Julia's own",
        "x[1] = Elsewhere.updates_a_part(q)" => "where `+` is not Julia's own",
        "keyword!(x, q; a = 3.0)" => "writes into an array it is given",
        "x .* plain!(x, q)" => "write into it on a line of its own",
        "step!(x, begin x[1] = 2.0; 1.5; end, 1)" => "an operand of the call sets a name or writes into an array",
        "(z = x; plain!(x, q); z)" => "which another value may share",
        "(for k in 1:2; x = x .* q; end; part!(x, q); x[1] * x[2])" => "write into a copy of it")
    (_, kernel, _) = only(lines_in(AuthorWrites, ["(x = zeros(3); lost = 2.0; v = $line; sum(x .* q) * lost)"]))
    refusal = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e end
    @test refusal isa GradientError
    @test occursin(reason, refusal.message)
end
# The name `lost` of the statement is not the one that the function reads.
@testset "a function of the author's writes: a name that is not defined where it was written" begin
    (_, kernel, _) = only(lines_in(AuthorWrites, ["(x = zeros(3); lost = 2.0; Elsewhere.undefined!(x, q); sum(x .* q) * lost)"]))
    @test_throws "lost" Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
end
# A name that the kernel has closed over is not the global one, for a value as for a function.
@testset "a function of the author's writes: what the kernel has closed over" begin
    q, y = [0.5, -0.8, 1.5], [1.1]
    kernel = AuthorWrites.kernel_with(2.0)
    value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(q, y)
    @test value ≈ sum((q .+ 0.25) .* q) * 2
    @test close_to(slope, difference((q, y) -> sum((q .+ 0.25) .* q) * 2, (q, y), 1); tolerance = 1e-8)
    kernel = AuthorWrites.kernel_with_function(AuthorWrites.doubled!)
    @test prepare(extract(kernel; want = :lp))(q, y) ≈ 2 * sum(abs2, q)
    refusal = try gradient_kernel(kernel; active = :q, want = :lp) catch e; e end
    @test refusal isa GradientError && occursin("not called by its global name", refusal.message)
end
# The core computes the update in a kernel's own statement with Julia's `+`, and Julia with that of the module.
@testset "an update where `+` is not Julia's own" begin
    for kernel in (AuthorWrites.Elsewhere.updates_in_a_kernel, AuthorWrites.Elsewhere.updates_all_in_a_kernel)
        refusal = try gradient_kernel(kernel; active = :q, want = :lp) catch e; e end
        @test refusal isa GradientError && occursin("where `+` is not Julia's own", refusal.message)
    end
    kernel = AuthorWrites.Elsewhere.calls_an_update
    @test prepare(gradient_kernel(kernel; active = :q, want = :lp))([0.5, 2.0]) == (100.5, [1.0, 0.0])
    @test prepare(extract(kernel; want = :lp))([0.5, 2.0]) == 100.5
end
