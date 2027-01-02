# What a loop leaves of a number that starts as an `Int`: after no pass it is still an `Int` in Julia, and the same
# number as a `Float64` in the gradient. Each form as a kernel of its own, against plain Julia, differences and Enzyme.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
import Enzyme, MutatingFunctions, SpecialFunctions, LogExpFunctions, ReactiveKernelsDistributionKernels
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module BehindLoops
using ReactiveKernels
using SpecialFunctions: loggamma, erf
using LogExpFunctions: log1pexp, logistic
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
by_type(s::Int) = 3.0
by_type(s::Float64) = 5.0
squared_and_twice(a) = (a^2, 2a)
whole_start(x) = (s = 0; for v in x; s += v; end; s)
# Helpers with recorded source.
@traceable function squares(x)
    out = zeros(length(x))
    for i in eachindex(x); out[i] = x[i]^2; end
    out
end
@traceable function sum_and_product(x)
    s, p = 0.0, 1.0
    for i in eachindex(x); s += x[i]^2; p *= x[i]; end
    (s, p)
end
@traceable function sum_of_squares(x)
    s = 0.0
    for i in eachindex(x); s += x[i]^2; end
    s
end
# Methods for two numbers, of which one alone can be an `Int`.
one_less(a::Int, b::Float64) = 3.0
one_less(a::Float64, b::Float64) = 5.0
mixed(a::Real, b::Real, x) = 5x
mixed(a::Int, b::Float64, x) = 3x
only_float(a::Float64, x) = a * x + 2x
third(a::Float32, x) = 3x
third(a::Real, x) = 5x

# The step that goes by the type in another statement than the loop, and in the cell of a plate.
@kernel two_statements(q::Vector{Float64}, y::Vector{Float64}) = begin
    s = begin
        t = 1
        for i in eachindex(y); t += y[i] * q[1]; end
        t
    end
    lp::Float64 = by_type(s) * q[2]
end
@kernel in_a_plate(q::Vector{Float64}, y::Vector{Float64}, z::Vector{Float64}) = begin
    s = begin
        t = 1
        for i in eachindex(y); t += y[i] * q[1]; end
        t
    end
    @plate for n in 1:length(z)
        l[n] = by_type(s) * z[n] * q[2]
    end
    lp::Float64 = sum(l)
end
end

"The kernel whose value is `line`, and the same as a function of `q` and `y`."
function behind(line)
    ex = Meta.parse(line)
    plain = Core.eval(BehindLoops, :((q, y) -> $(deepcopy(ex))))
    # From Julia 1.12 on a function that was made in the same statement cannot be called there otherwise.
    Core.eval(BehindLoops, :(@kernel $(gensym(:line))(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = $ex; end)), (q, y) -> Base.invokelatest(plain, q, y)
end
bytes_behind(f, q, y) = kept_bytes(f, q, y)
function check_behind((kernel, plain), inputs)
    g = gradient_kernel(kernel; active = :q, want = :lp)
    ours, enzyme = prepare(g), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for (q, y) in inputs
        value, slope = ours(q, y)
        @test isapprox(value, plain(q, y); rtol = 1e-14, atol = 1e-14)
        true_ones = difference(plain, (q, y), 1)
        @test close_to(slope, true_ones; tolerance = 1e-8)
        theirs = ask_enzyme(enzyme, q, y)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-8)
        reused = prepare_nonallocating(g, q, y)
        @test same_with_reused(reused(q, y), (value, slope))
        @test bytes_behind(reused, q, y) == 0
    end
end

# With entries and with none, so with a pass and without one.
@testset "behind a loop that starts at a whole number: $line" for line in (
        "begin; s = 0; for i in eachindex(y); s += y[i] * q[1]; end; s * q[2] + q[1]; end",
        "begin; s = 1; for i in eachindex(y); s += 0.5; end; s / 2 * q[2]; end",
        "begin; s = 0; for i in eachindex(y); s += y[i] * q[1]; end; loggamma(s + 5) * q[2] + log1pexp(s) + logistic(s) * erf(s) + hypot(s, 1.0); end",
        "begin; s = 0; for i in eachindex(y); s += y[i]; end; loggamma(s + 5) * q[2] + log1pexp(s) + logistic(s) * erf(s) + mod(s, 2) * q[1]; end",
        "begin; s = 0; for i in eachindex(y); s += y[i] * q[1]; end; squared_and_twice(s)[1] + sum(sin.(s .+ q)) + exp(s); end",
        "begin; s = 1; for k in 1:2; for i in eachindex(y); s += y[i] * q[1]; end; end; s * q[2]; end",
        "begin; s = 0.5; for i in eachindex(y); s = i; end; s * q[1]; end",
        "begin; s = 0f0; for i in eachindex(y); s += y[i] * q[1]; end; s; end",
        "begin; s = 0f0; for i in eachindex(y); s += y[i] * q[1]; end; t = s; for i in 2:length(y); t += y[i] * q[2]; end; t; end",
        "begin; s = 1; for i in 2:length(y); s += y[i]; end; t = 1; for i in eachindex(y); t += y[i]; end; s * t * q[1] + s / t * q[2] + max(s, t); end",
        "begin; s = 1; for i in 1:2; s += q[i]; end; s isa Int ? q[1] : by_type(s) * q[2]; end")
    check_behind(behind(line), [([0.5, -0.8, 1.5], [1.1, 0.4, -0.6]), ([0.5, -0.8, 1.5], Float64[]), ([-0.4, 1.2, -0.7], [1.1])])
end
# The law and the function take no `Int`, so Julia throws where no pass runs.
@testset "behind a loop that starts at a whole number: $call" for call in ("normal(s, 1.0).logpdf(q[2])", "only_float(s, q[2])")
    kernel, plain = behind("begin; s = 0; for i in eachindex(y); s += y[i] * q[1]; end; $call; end")
    check_behind((kernel, plain), [([0.5, -0.8, 1.5], [1.1, 0.4, -0.6])])
    @test_throws MethodError plain([0.5, -0.8], Float64[])
end
const GOES_BY_TYPE = r"a step that goes by the type of (`[a-z]`|`s` or `t`|a number), where Julia can have an? `(Int|Float32)` and the gradient has a `Float64`"
@testset "a whole number at the start of a loop in a plain helper" begin
    inputs = [([0.5], [2.0, 3.0]), ([0.5], Float64[])]
    check_behind(behind("whole_start(y .* q[1]) * q[1]"), inputs)
    kernel, plain = behind("by_type(whole_start(y .* q[1])) * q[1]")
    # With no pass, Julia dispatches on Int instead of Float64.
    @test plain(inputs[1]...) == 2.5
    @test plain(inputs[2]...) == 1.5
    @test_throws GOES_BY_TYPE gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a step that goes by the type behind a loop: $line" for line in (
        "s isa Int ? 3 * q[2] : s * q[2]", "by_type(s) * q[2]", "typeof(s) === Int ? q[2] : q[1]", "s === 1 ? q[1] : q[2]", "zero(s) isa Int ? q[1] : q[2]",
        "begin; r = s + 1; r isa Int ? q[1] : q[2]; end", "begin; r = 0.0; for i in 1:2; r += by_type(s) * q[i]; end; r; end",
        "begin; x = [s, 2]; eltype(x) === Int ? q[1] : q[2]; end", "begin; x = [s, s]; x[1] = q[1]; x[1] * q[2]; end",
        "begin; r = s; for i in 1:2; r += 1; end; by_type(r) * q[1]; end", "let r = s; r isa Int ? q[1] : q[2]; end",
        "sum(by_type.(s) .* q)")
    kernel, _ = behind("begin; s = 1; for i in eachindex(y); s += y[i] * q[1]; end; $line; end")
    @test_throws GOES_BY_TYPE gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a step that goes by the type of what this loop leaves: $loop" for loop in (
        "s = 1; for i in eachindex(y); s += 0.5; end", "s = 1; for k in 1:2; for i in eachindex(y); s += y[i] * q[1]; end; end",
        "s = 0.5; for i in 1:2; s = i; end", "s = 0f0; for i in eachindex(y); s += y[i] * q[1]; end",
        "s = 1; x = zeros(3); for i in eachindex(y); s += y[i] * q[1]; x = x .+ q; end", "s = sum(y; init = 1)")
    kernel, _ = behind("begin; $loop; (s isa Float64 ? q[1] : q[2]) + by_type(s) * q[1]; end")
    @test_throws GOES_BY_TYPE gradient_kernel(kernel; active = :q, want = :lp)
end
# With one entry in `y` the first of the two loops makes no pass, and the second one does.
@testset "two numbers of which one alone can have another type: $line" for line in ("one_less(s, t) * q[2]", "mixed(s, t, q[2])", "mixed(s, 2.0 * t, q[2])")
    kernel, _ = behind("begin; s = 1; for i in 2:length(y); s += y[i]; end; t = 1; for i in eachindex(y); t += y[i]; end; $line; end")
    @test_throws GOES_BY_TYPE gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "two numbers that can have two other types" begin
    kernel, _ = behind("begin; s = 1; for i in eachindex(y); s += y[i]; end; t = 0f0; for i in eachindex(y); t += y[i]; end; (s + t) isa Float64 ? q[1] : q[2]; end")
    @test_throws "a step that goes by the type of `s` or `t`, where Julia can have a `Float32` or an `Int`" gradient_kernel(kernel; active = :q, want = :lp)
end
# A conversion takes the number and not its type, also the one that a `Float32` as the kernel's value asks for.
@testset "a conversion of what a loop leaves: $line" for line in ("s", "Float32(s) * q[1]", "convert(Float32, s) * q[1]", "Float64(s) * q[1]")
    kernel = Core.eval(BehindLoops, :(@kernel $(gensym(:short))(q::Vector{Float32}, y::Vector{Float64}) = begin
        lp::Float32 = begin; s = 0.0f0; for i in eachindex(y); s += y[i] * q[1]; end; $(Meta.parse(line)); end
    end))
    g = gradient_kernel(kernel; active = :q, want = :lp)
    for y in ([1.1, 0.4, -0.6], Float64[], [1.1])
        q, whole = Float32[0.5, -0.8], line == "s"
        s, by_s = sum(y) * q[1], sum(y)
        value, slope = prepare(g)(q, y)
        @test value isa Float32 && value ≈ Float32(whole ? s : s * q[1]) && slope ≈ Float32[whole ? by_s : by_s * q[1] + s, 0]
        reused = prepare_nonallocating(g, q, y)
        @test same_with_reused(reused(q, y), (value, slope)) && bytes_behind(reused, q, y) == 0
    end
end
@testset "a conversion that keeps the type of what a loop leaves" begin
    kernel, _ = behind("begin; s = 0f0; for i in eachindex(y); s += y[i]; end; Real(s) isa Float64 ? q[1] : q[2]; end")
    @test_throws GOES_BY_TYPE gradient_kernel(kernel; active = :q, want = :lp)
end
# One value from two sources with two other types: two arms, and a pass and what stands in front of the loop.
@testset "a number that can have two other types: $line" for line in ("r = q[1] > 0 ? s : t", "r = t; for i in eachindex(y); r = i; end")
    kernel, _ = behind("begin; s = 1; for i in 3:length(y); s += y[i]; end; t = 0f0; for i in 3:length(y); t += y[i]; end; $line; by_type(r) * q[2]; end")
    @test_throws r"where Julia can have a `Float32` or an `Int`" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a number that has three types in a loop" begin
    kernel, _ = behind("begin; c = 0f0; d = 1; s = 0.0; for i in eachindex(y); s += third(c, q[2]); c = d; d += y[i]; end; s; end")
    @test_throws "a loop in which `c` is a Float32 and then a Float64, so that its passes compute with different types" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "two numbers that change their types in a pass" begin
    kernel, _ = behind("begin; c = 0.5; d = 1; s = 0.0; for i in eachindex(y); s += mixed(c, d, q[2]); c = i; d += y[i]; end; s; end")
    @test_throws "a loop in which `c` is a Float64 and then a Int64, so that its passes compute with different types" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a step that goes by the type in $name" for name in (:two_statements, :in_a_plate)
    @test_throws GOES_BY_TYPE gradient_kernel(getfield(BehindLoops, name); active = :q, want = :lp)
end
# The way back of a called loop can stand behind the whole statement. What the loop has read may be written over by then.
@testset "an array that a called loop reads and the kernel then writes into: $line" for (line, is_taken) in (
        "begin; x = copy(q); a, c = sum_and_product(x); x[1] = 5.0; a * c + sum(x); end" => false,
        "begin; x = copy(q); a, c = sum_and_product(x); x .= 2 .* x; a * c + sum(x); end" => false,
        "begin; x, s = copy(q), 0.0; for k in 1:2; a, c = sum_and_product(x); x[k] = 5.0; s += a * c + sum(x); end; s; end" => false,
        "begin; s = 0.0; for k in 1:2; x = q .* k; v = squares(x); x[1] = 5.0; s += sum(v) + sum(x); end; s; end" => false,
        "begin; x = copy(q); v = squares(x); x[1] = 5.0; sum(v .* v) + sum(x); end" => false,
        "begin; x = copy(q); v = squares(x); x .= 2 .* x; sum(v .* v) + sum(x); end" => false,
        "begin; x = copy(q); v = squares(x); x[1] = 5.0; sum(v) + sum(x); end" => true,
        "begin; x = copy(q); v = squares(x); x .= 2 .* x; sum(v) + sum(x); end" => true,
        "begin; x = copy(q); a = sum_of_squares(x); x[1] = 5.0; a * 2 + sum(x); end" => true,
        "begin; x = copy(q); x[1] = 5.0; v = squares(x); sum(v) + sum(x); end" => true,
        "begin; x = copy(q); x[1] = 5.0; a, c = sum_and_product(x); a * c + sum(x); end" => true)
    kernel, plain = behind(line)
    # Right, or refused: never a slope of what stands there afterwards.
    g = try gradient_kernel(kernel; active = :q, want = :lp) catch e; e isa GradientError ? e : rethrow() end
    @test !is_taken || !(g isa GradientError)
    g isa GradientError || foreach(((3.0, 2.0), (0.5, -0.8, 1.5))) do entries
        q, y = collect(entries), Float64[]
        value, slope = prepare(g)(q, y)
        @test value ≈ plain(q, y) && close_to(slope, difference(plain, (q, y), 1); tolerance = 1e-8)
    end
end
