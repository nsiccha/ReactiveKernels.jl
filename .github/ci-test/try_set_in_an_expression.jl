# A copy without Enzyme and without the memory of a call.
# A name that is set inside of an expression, as in `q[k += 1]`: what is set holds from there on, and the expression runs
# once. Each form as a kernel of its own, against plain Julia, differences and Enzyme.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
import MutatingFunctions
isdefined(@__MODULE__, :difference) || include("differences.jl")
no_enzyme(xs...; ks...) = nothing

module SetInAnExpression
using ReactiveKernels, LinearAlgebra
product((a, b)) = a * b
part(x, y) = x * sum(y)
keyed(x; k) = x * sum(k)
@traceable marked(x) = (v = copy(x); v .= part.(v, Ref(v)); v)
end

"The kernel whose value is `line`, and the same as a function of `q` and `y`."
function read_with(line)
    ex = Meta.parse("begin; $line; end")
    plain = Core.eval(SetInAnExpression, :((q, y) -> $(deepcopy(ex))))
    Core.eval(SetInAnExpression, :(@kernel $(gensym(:line))(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = $ex; end)), plain
end
bytes_of_a_read(f::F, q, y) where {F} = (f(q, y); f(q, y); (f(q, y); 0))
function check_read((kernel, plain), inputs; bytes = 0)
    g = gradient_kernel(kernel; active = :q, want = :lp)
    ours, enzyme = prepare(g), no_enzyme(kernel, nothing; active = :q, want = :lp)
    for (q, y) in inputs
        value, slope = ours(q, y)
        @test isapprox(value, plain(q, y); rtol = 1e-14, atol = 1e-14)
        true_ones = difference(plain, (q, y), 1)
        @test close_to(slope, true_ones; tolerance = 1e-8)
        theirs = no_enzyme(enzyme, q, y)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-8)
        reused = prepare_nonallocating(g, q, y)
        @test same_with_reused(reused(q, y), (value, slope))
        bytes === nothing || @test bytes_of_a_read(reused, q, y) == bytes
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
# A head or a `local` that binds several names at once has them for itself, and the ones outside stay what they are.
const TWO_AT_ONCE = ["a = q[1]; s = 0.0; let (a, b) = (q[2], 2.0); s = a * b; end; s * a", "a = q[1]; s = 0.0; for i in 1:3; local a, b = q[i], 2.0; s += a * b; end; s * a",
    "a = q[1]; s = 0.0; let; local a, b = q[2], 2.0; s = a * b; end; s * a", "a = q[1]; s = 0.0; for i in 1:2; local a::Float64, b = q[i], 2.0; s += a * b; end; s * a",
    "a = q[1]; s = 0.0; let (; a, b) = (a = q[2], b = 2.0); s = a * b; end; s * a", "s = 0.0; k = 0; for i in 1:3; let (a, b) = (q[i], k += 1); s += a * b; end; end; s * k",
    "a = q[1]; s = 0.0; for i in 1:3; let (a, b) = (q[2], 2.0); s += a * b * i; end; s += a; end; s * a", "a = q[1]; b = 1.0; s = 0.0; for i in 1:2; (a, b) = (q[i], b + 1.0); s += a * b; end; s * a * b"]
# `end` belongs to the innermost index around it, and to the array before that index, if it stands in there.
const WHOSE_END = ["w = (1.0, 2.0); q[1] * w[y[end] > 0 ? 1 : 2]", "w = (1.0, 2.0); s = 0.0; for i in 1:3; s += q[i] * w[y[end] > 0 ? 1 : 2]; end; s", "w = (1.0, 2.0, 4.0); q[1] * w[(y .* 2)[end] > 0 ? 1 : end]",
    "w = (q[1], q[2], q[3]); w[(1, end)[2]] * 2", "q[(1, end)[2]] * 2"]
# Julia takes the right side of a write before the index.
const IN_A_WRITE = ["k = 0; x = copy(q); (k += 1; x)[end] = 2.0; sum(x) * k", "x = copy(q); x[1] = (x[2] = 5.0); x[1] * y[1] + x[2] * y[2]", "x = copy(q); z = copy(q); x[(z[1] = 2.0; 1)] = q[2]; sum(x .* z)",
    "x = copy(q); x[(x[2] = 1.0; 2)] = q[3]; x[1] * y[1] + x[2] * y[2]", "x = copy(q); x[1] = (x[1] = 5.0; q[2]); x[1] * y[1] + x[2] * y[2]"]
const EACH_FORM = [IN_AN_INDEX; IN_A_HEAD; TWO_AT_ONCE; WHOSE_END; IN_A_WRITE]
@testset "a name set in an expression: $line" for line in EACH_FORM
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3, 0.4, 0.9])])
end
# The same in each pass of a loop around it. Some of these are refused, as an array from every pass would be needed.
@testset "a name set in an expression, in a loop" begin
    taken = 0
    for line in EACH_FORM
        both = read_with("total = 0.0; for n in 1:2; total += n * begin; $line; end; end; total")
        try
            Base.invokelatest(gradient_kernel, first(both); active = :q, want = :lp)
        catch e
            e isa GradientError || rethrow()
            continue
        end
        @testset "in a loop: $line" begin
            Base.invokelatest(check_read, both, [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3, 0.4, 0.9])])
        end
        taken += 1
    end
    println("  a name set in an expression, in a loop: $taken of $(length(EACH_FORM)) taken")
    @test taken >= 40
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
        "k = 0; s = 0.0; for i in 1:2; s += 0 < (k += 1) < 3 ? q[1] : q[2]; end; s * q[k]" => "sets or writes in its middle", "k = 0; s = sum(product, zip((k += 1; q), q)); s * k" => "sets or writes what the `sum` runs over",
        "k = 0; let k = (k += 1; 5); end; q[k + 1]" => "whose head sets `k` of the outside", "k = 0; s = 0.0; for j in 1:3; let k = (k += 1; 2); s += q[k]; end; end; s * k" => "whose head sets `k` of the outside",
        "x = copy(q); s = x[(x .= y[1] .* x; 1)]; s * sum(x)" => "stands before the write as an operand",
        "x = copy(q); z = copy(y); x[(z[1] += 1.0; 1)] += q[2]; sum(x) * z[1]" => "writes into what its", "x = copy(q); z = copy(q); x[(z[1] = 2.0; 1)] = z[1]; sum(x) * z[1]" => "whose index writes into what its right side reads",
        "x = copy(q); z = copy(y); x[z[1] > 0 ? 1 : 2] = (z[1] = -1.0; q[3]); x[1] * z[1]" => "whose right side writes into what its index reads",
        "x = copy(q); z = 2 .* q; x .+= (x = z; 1.0); sum(x)" => "whose value sets `x`", "x = copy(q); z = 2 .* q; x .= (x = z; 1.0); sum(x)" => "whose value sets `x`",
        # What is computed already has hold of its array while the next part runs, and `x .*= 2` is another array here.
        "x = copy(q); x[(x .*= 2.0; 1)] = q[3]; sum(x)" => "which another value may share", "x = copy(q); x[(y[1] > 0 && (x .*= 2.0); 1)] = q[3]; sum(x)" => "which another value may share",
        "X = copy(q * y'); X[1, (X .*= 2.0; 2)] = q[3]; sum(X)" => "which another value may share", "x = copy(q[1:3]); s = 0.0; for (v, w) in zip(x, (x .*= 2.0; y)); s += v * w; end; s" => "which another value may share",
        # A loop would compute the function in each of its passes.
        "z = copy(y); s = sum((z[1] += 1.0; abs2), q; init = 0.0); s * z[1]" => "sets or writes before it is known", "k = 0; s = sum((k += 1; abs2), q); s * k" => "sets or writes before it is known",
        "k = 0; s = maximum((k += 1; abs2), q); s * k" => "sets or writes before it is known",
        # Julia has no value for this either.
        "k = 2.0; let k; k * q[1]; end" => "is read before it is set"]
    @test_throws why Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
@testset "a name set on a line of its own" for line in ["k = 1; k += 1; s = 1 < k < 5 ? q[1] : q[2]; s * k", "k = 0; k += 1; s = sum(product, zip(q, q)); s * k", "k = 0; k += 1; let k = 5; end; q[k + 1]",
        "x = copy(q); z = copy(y); z[1] += 1.0; x[1] += q[2]; sum(x) * z[1]", "x = copy(q); x .*= 2.0; x[1] = q[3]; sum(x)", "x = copy(q[1:3]); x .*= 2.0; s = 0.0; for (v, w) in zip(x, y); s += v * w; end; s",
        "z = copy(y); z[1] += 1.0; s = sum(abs2, q; init = 0.0); s * z[1]",
        # The write goes into the array that had the name, and nothing shows it then.
        "x = copy(q); x[(x = 2 .* q; 1)] = q[3]; sum(x)", "x = copy(q); z = x; x[(x = 2 .* q; 1)] = q[3]; sum(x) + sum(z)"]
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6])])
end
# In what stands inside a call, and in a write into a part of an array.
@testset "a name set in a call or in a part that is written: $line" for line in [
        "k = 0; s = q[(k += 1; sum(i for i in 1:k))]; s * k", "k = 0; s = 0.0; for t in 1:2; s += q[(k += 1; sum(1 for i in 1:k))]; end; s * k", "k = 0; s = q[(i -> i + 1)((k += 1; k))]; s * k",
        "k = 0; s = q[((k += 1); (i -> i + k)(1))]; s * k", "k = 0; s = q[let; k = 1; sum(i for i in 1:2) - 1; end]; s * k", "k = 0; s = foldl(+, (k += 1; q)); s * k",
        "k = 0; s = mapreduce(abs2, +, (k += 1; q)); s * k", "k = 0; s = (abs2 ∘ abs)((k += 1; q[1])); s * k", "k = 0; s = ntuple(i -> q[i] * 2, 2)[(k += 1)]; s * k",
        # These ask for the function once.
        "k = 0; s = foldl((k += 1; +), q); s * k", "k = 0; s = mapreduce((k += 1; abs2), +, q); s * k",
        "x = copy(q); k = 0; x[(k += 1):end] .= 2.0; sum(x) * k", "x = copy(q); k = 0; x[(k += 1):end] .*= q[2]; sum(x) * k", "x = copy(q); k = 1; append!(x, (k += 1; q)); sum(x) * k",
        "X = q * y'; k = 0; X[(k += 1), :] .= y; sum(X) * k", "X = q * y'; k = 1; X[:, (k += 1)] .*= y[k]; sum(X .* X) * k", "x = copy(q); a = q[1]; push!(x, (a = a * 2; a)); sum(x) * a",
        # Julia computes which part it is, then the value, and writes last.
        "x = copy(q); z = copy(y); x[(z[1] = 2.0; 1):2] .= z[1]; sum(x) * z[1]", "x = copy(q); z = copy(y); x[(z[1] > 0 ? 1 : 2):3] .= (z[1] = -1.0; q[3]); sum(x) * z[1]",
        # It asks a list for its places as it writes, and a mask before it has the value.
        "x = copy(q); p = [1, 2]; x[p] .= (p[1] = 3; q[2]); sum(x)", "x = copy(q); m = [true, false, true, false]; x[m] .= (m[1] ? 2.0 : 3.0); m[1] = false; sum(x)"]
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3, 0.4, 0.9])])
end
@testset "a name set in a call or in a part that is written, refused: $line" for (line, why) in [
        "x = copy(q); m = [true, false, true, false]; x[m] .= (m[1] = false; 2.0); sum(x)" => "writes into the mask", "X = q * y'; m = [true, false, true, false]; X[m, 1] .= (m[1] = false; 2.0); sum(X)" => "writes into the mask",
        "x = copy(q); m = [true, false, true, false]; view(x, m) .= (m[1] = false; 2.0); sum(x)" => "writes into the mask", "x = copy(q); z = 2 .* q; x[1:2] .= (x = z; 1.0); sum(x)" => "whose value sets `x`",
        "x = copy(q); z = 2 .* q; fill!(x, (x = z; 1.0)); sum(x)" => "whose value sets `x`", "k = 0; s = q[(i -> (k = 2; i))(1)]; s * (k + 1)" => "sets `k`, a name from outside of it",
        "k = 0; s = sum(v * 2 for v in (k += 1; q)); s * k" => "`k` is set where a generator", "k = 0; s = sum((v * 2 for v in q); init = (k += 1; 0.0)); s * k" => "`k` is set where a generator",
        "k = 0; s = sum(v for v in q if v > (k += 1; -1.0)); s * k" => "sets `k`, a name from outside of it", "k = 0; s = Base.Fix2(*, (k += 1; 2.0))(q[1]); s * k" => "`k` is set where a generator",
        "k = 0; s = sum(map((k += 1; abs2), q)); s * k" => "sets or writes before it is known", "k = 0; x = copy(q); map!((k += 1; abs2), x, q); sum(x) * k" => "sets or writes before it is known",
        "k = 0; x = copy(q); accumulate!((k += 1; +), x, q); sum(x) * k" => "sets or writes before it is known",
        "X = q * y'; p = [1, 2]; X[p, (p .= 3; 1)] .= 2.0; sum(X)" => "which another value may share", "x = copy(q); x[(x .*= 2.0; 1):2] .*= 2.0; sum(x)" => "which another value may share",
        "x = copy(q); p = [1, 2]; x[p] .= (p .= 3; q[2]); sum(x)" => "which another value may share", "x = copy(q); p = [1, 2]; x[p] .*= (p .= 3; 2.0); sum(x)" => "which another value may share",
        "x = copy(q); p = [1, 2]; view(x, p) .= (p .= 3; q[2]); sum(x)" => "stands before the write as an operand", "x = copy(q); s = 0.0; for i in 1:2; p = [1, 2]; x[p] .= (p .= 3; q[i]); s += sum(x); end; s" => "which another value may share"]
    @test_throws why Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
# The largest or smallest entry of an array that a pass makes: that array and its slope were made anew in each pass.
@testset "an extremum of what a pass makes: $line" for line in ("s = 0.0; for n in 1:2; s += n * maximum(q[2:end]); end; s", "s = 0.0; for n in 1:3; s += n * minimum(q .* n); end; s",
        "s = 0.0; for a in y; s += maximum(abs, q[2:end]) * a; end; s", "s = 0.0; for a in y; s += maximum(q .* a) - minimum(q[1:3]); end; s")
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6]), (-Q, [-0.3])])
end
# `v .= f.(x, Ref(v))`: Julia writes into `v` entry by entry, so each entry reads those before it. The entries were all
# computed from the old `v`, which gave 60 instead of 140 for the first of these with `y = [2, 4]` and `q = [1, 2]`.
@testset "read while it is written: $line" for line in ("v = copy(y); v .= part.(v, Ref(v)); sum(v .* q[1])", "v = copy(y); v .+= part.(y, Ref(v)); sum(v .* q[1])", "v = copy(y); v .= part.(v, (v,)); sum(v .* q[1])",
        "v = copy(y); v .= part.(v, [v]); sum(v .* q[1])", "v = copy(y); v .= 2 .* part.(v, Ref(v)) .+ 1; sum(v .* q[1])", "v = copy(y); v .= part.(v, Ref(view(v, 1:1))); sum(v .* q[1])",
        "v = copy(y); for k in 1:2; v .= part.(v, Ref(v)); end; sum(v .* q[1])", "M = copy(y * y'); M .= M .+ sum.(eachrow(M)); sum(M) * q[1]")
    @test_throws "each reads those before it" Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
# The same with a keyword, or where the gradient flows through what the `Ref` holds.
@testset "read while it is written, refused: $line" for line in ("v = copy(y); v .= keyed.(y; k = v); sum(v .* q[1])", "v = copy(y); v .= keyed.(y, k = v); sum(v .* q[1])", "sum(marked(q))",
        "v = copy(q); v .= part.(v, Ref(v)); sum(v)", "M = copy(q * y'); M .= part.(M, Ref(M)); sum(M)", "M = copy(q * y'); M .= M .+ sum.(eachrow(M)); sum(M)")
    @test_throws GradientError Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
# What Julia computes before it writes, what it copies, and what reads only entries that are written later.
@testset "read before it is written: $line" for line in ("v = copy(q); v .= v .* sum(v); sum(v)", "v = copy(q); w = 2 .* q; v .= v .* w; sum(v .* w)", "M = copy(q * (q .+ 1.0)'); M .= M' .* 2; sum(M .* q)", "v = copy(q); v .= v .* cumsum(v); sum(v)")
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6])])
end
# These take memory in a call that is used again, with or without the write: a `Ref` beside data, and a `Symmetric` under a dot.
@testset "read before it is written, value and slope: $line" for line in ("v = copy(y); v = part.(v, Ref(v)); sum(v .* q[1])", "v = copy(y); v .= part.(v, Ref(.-v)); sum(v .* q[1])", "v = copy(y); v .= part.(v, Ref(2 .* v)); sum(v .* q[1])", "v = copy(y); v .= part.(v, Ref(v[1])); sum(v .* q[1])",
        "M = copy(q * (q .+ 1.0)'); M .= Symmetric(M) .* 2; sum(M .* q)", "M = copy(q * (q .+ 1.0)'); M .+= Symmetric(M); sum(M .* q)", "M = copy(q * (q .+ 1.0)'); M .= Symmetric(M, :L); sum(M .* q)", "M = copy(q * (q .+ 1.0)'); M .= Symmetric(M, :U) .* 2 .+ M'; sum(M .* q)")
    Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6])]; bytes = nothing)
end
# Before Julia 1.12 these read what the columns before have written; since then Julia copies the matrix.
@testset "a `Symmetric` in a write into its matrix: $line" for line in ("M = copy(q * (q .+ 1.0)'); M .= Symmetric(M, :L) .* 2; sum(M .* q)", "M = copy(q * (q .+ 1.0)'); M .+= Symmetric(M, :L); sum(M .* q)",
        "M = copy(q * (q .+ 1.0)'); M .*= Hermitian(M, :L); sum(M .* q)", "M = copy(q * (q .+ 1.0)'); M .+= Symmetric(M'); sum(M .* q)")
    VERSION < v"1.12-" ? (@test_throws "each reads those before it" Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)) :
        Base.invokelatest(check_read, read_with(line), [(Q, [0.8, -1.1, 0.6])]; bytes = nothing)
end
@testset "a second name set by what is written: $line" for line in ("v = copy(y); v .= part.((w = v; y), Ref(w)); sum(v .* q[1])", "v = copy(y); v .= (w = v; 2 .* v); sum(w .* q[1])", "v = copy(q); v .+= (w = v; 2 .* v); sum(w .* q)")
    @test_throws "which another value may share" Base.invokelatest(gradient_kernel, first(read_with(line)); active = :q, want = :lp)
end
