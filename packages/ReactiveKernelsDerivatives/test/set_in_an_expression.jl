# A name that is set inside of an expression, as in `q[k += 1]`: what is set holds from there on, and the expression runs
# once. Each form as a kernel of its own, against plain Julia, differences and Enzyme.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
import Enzyme, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

module SetInAnIndex
using ReactiveKernels
end

"The kernel whose value is `line`, and the same as a function of `q` and `y`."
function read_with(line)
    ex = Meta.parse("begin; $line; end")
    plain = Core.eval(SetInAnIndex, :((q, y) -> $(deepcopy(ex))))
    Core.eval(SetInAnIndex, :(@kernel $(gensym(:line))(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = $ex; end)), plain
end
bytes_of_a_read(f::F, q, y) where {F} = (f(q, y); f(q, y); @allocated f(q, y))
function check_read((kernel, plain), inputs)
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
        @test isequal(reused(q, y), (value, slope))
        @test bytes_of_a_read(reused, q, y) == 0
    end
end
const Q = [0.31, -0.42, 0.53, 0.7]
const IN_AN_INDEX = ["k = 0; s = q[k += 1]; s += 2 * q[k += 1]; s += 3 * q[k += 1]; s", "k = 0; q[k += 1] * q[k += 1] + k", "k = 0; muladd(q[k += 1], q[k += 1], q[k += 1]) * k",
    "k = 0; a, b = q[k += 1], q[k += 1]; (a - b) * k", "k = 1; t = (q[k += 1], k); t[1] * t[2]", "k = 1; q[1 + (k = 2)] * k", "a = q[1]; s = y[(a = a * q[2]; 1)]; s * a",
    "k = 1; q[let j = 2; k += j; k; end] * k", "k = 1; q[k < 2 ? (k = 3) : 1] * k", "k = 1; q[y[k += 1] > 0 ? 1 : 2] * k", "k = 0; q[q[k += 1] > 0 ? end : 1] * k",
    "k = 0; t = (q[1], q[2], q[3]); (t[k += 1] + 2 * t[k += 1]) * k", "k = 0; t = (1.0, 2.0, 3.0); (q[1] * t[k += 1] + t[k += 1]) * k",
    "k = 1; sum(q[(k += 1):3]) * k", "k = 1; v = q[(k = 2; 1:k)]; sum(v) * k", "k = 0; maximum(q[(k += 1):end]) * k", "k = 0; sum(q[[k += 1, k += 1]]) * k",
    "k = 1; A = q * y'; A[k += 1, k] * k", "k = 0; A = q * y'; A[k += 1, :][end] * k", "x = copy(q); s = x[(x = x .+ 1; 1)]; s * sum(x)", "x = copy(q); s = x[(x = x[1:2]; end)]; s * sum(x)",
    # `end` asks a name again, and takes the value of anything else.
    "k = 0; s = (k += 1; q)[end]; s * q[k]", "k = 0; q[(k += 1; 1:2)][end] * k", "k = 0; (k += 1; q .* 2)[(k += 1; end)] * k"]
const IN_A_HEAD = ["w = (1.0, 2.0, 4.0); k = 0; s = 0.0; for i in 1:2; s += w[k += 1] * q[i]; end; s", "k = 0; s = 0.0; for i in (k += 1; 1:2); k += 1; s += i * q[k]; end; s",
    "k = 0; s = 0.0; for i in 1:3; let a = (k += 1); s += a * q[k]; end; end; s", "k = 0; s = 0.0; for j in 1:3; for i in (k += 1; 1:2); s += i * q[k]; end; end; s",
    "k = 0; s = 0.0; let a = (k += 1), b = (a += 1; k); s = q[a] * q[b]; end; s * q[k + 1]", "k = 0; s = 0.0; for j in 1:3; let a = 1, b = (a += j; 1); s += a * q[b]; end; end; s",
    "k = 0; s = 0.0; for j in 1:2, i in (k += 1; 1:k); s += i * q[k]; end; s * k", "k = 0; s = 0.0; for k in (k += 1; 1:3); s += q[k]; end; s * q[k + 1]", "s = 0.0; for i in (n = 2; 1:n); s += n * q[i]; n += 1; end; s",
    "k = 0; s = 0.0; for (i, v) in enumerate((k += 1; q)); s += i * v * k; k += 1; end; s * k", "k = 0; s = 0.0; for (v, w) in zip((k += 1; q), (k += 1; y)); s += w * v * k; k += 1; end; s * k",
    "x = copy(q); s = 0.0; for v in (x = x .* 2; x); s += v * x[1]; x = x .+ 1; end; s + sum(x)", "x = copy(q); s = 0.0; for i in (x .= x .* 2; 1:3); s += x[i]; x .= x .+ 1; end; s + sum(x)",
    "x = copy(q); s = 0.0; for i in 1:2; for j in (x .= x .* 2; 1:2); s += x[j]; end; end; s + sum(x)", "x = copy(q); s = 0.0; for i in 1:2; let a = (x[1] = q[i]; 2.0); s += a * x[1]; end; end; s + sum(x)"]
@testset "a name set in an expression: $line" for line in [IN_AN_INDEX; IN_A_HEAD]
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3, 0.4, 0.9])])
end
# The same in each pass of a loop around it. Some of these are refused, as an array from every pass would be needed.
@testset "a name set in an expression, in a loop" begin
    taken = 0
    for line in [IN_AN_INDEX; IN_A_HEAD]
        both = read_with("total = 0.0; for n in 1:2; total += n * begin; $line; end; end; total")
        try
            Base.invokelatest(gradient_kernel, first(both); active = :q, want = :lp)
        catch e
            e isa GradientError || rethrow()
            continue
        end
        Base.invokelatest(check_read, both, [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3, 0.4, 0.9])])
        taken += 1
    end
    println("  a name set in an expression, in a loop: $taken of $(length(IN_AN_INDEX) + length(IN_A_HEAD)) taken")
    @test taken >= 25
end
# With no pass, one and several.
@testset "a name set in an expression of a loop: $line" for line in ["k = 0; s = 0.0; for i in eachindex(y); s += q[k += 1] * y[i]; end; s * q[1]", "k = 0; s = 0.0; for v in y; s += v * q[(k += 1; k)] * k; end; s * k",
        "k = 0; s = 0.0; for i in eachindex(y); v = q[k += 1]; s += v * q[k] + v^2; end; s + q[k + 1]", "k = 0; s = 0.0; for i in eachindex(y); if y[i] > 0; s += q[k += 1] * i; end; end; s * k"]
    Base.invokelatest(check_read, read_with(line), [(Q, Float64[]), (Q, [0.8]), (Q, [0.8, -1.1, 0.6])])
end
# What would run twice, or lose what it sets. Each is right on a line of its own.
@testset "a name set in an expression, refused: $line" for (line, why) in [
        # An operand in the middle of a chain stands in two comparisons, and Julia computes it once.
        "k = 1; s = 1 < (k += 1) < 5 ? q[1] : q[2]; s * k" => "sets or writes in its middle", "k = 1; s = 0 < (k += 1) < (k += 1) < 9 ? q[1] : q[2]; s * k" => "sets or writes in its middle",
        "k = 0; s = 0.0; for i in 1:2; s += 0 < (k += 1) < 3 ? q[1] : q[2]; end; s * q[k]" => "sets or writes in its middle", "k = 0; s = sum(prod, zip((k += 1; q), q)); s * k" => "sets or writes what the `sum` runs over",
        "k = 0; let k = (k += 1; 5); end; q[k + 1]" => "whose head sets `k` of the outside", "k = 0; s = 0.0; for j in 1:3; let k = (k += 1; 2); s += q[k]; end; end; s * k" => "whose head sets `k` of the outside",
        "x = copy(q); s = x[(x .= y[1] .* x; 1)]; s * sum(x)" => "stands before the write as an operand"]
    @test_throws why Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
@testset "a name set on a line of its own" for line in ["k = 1; k += 1; s = 1 < k < 5 ? q[1] : q[2]; s * k", "k = 0; k += 1; s = sum(prod, zip(q, q)); s * k", "k = 0; k += 1; let k = 5; end; q[k + 1]"]
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6])])
end
