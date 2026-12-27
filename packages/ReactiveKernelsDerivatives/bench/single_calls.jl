# Single calls in a kernel: which of them the generated gradient takes, and whether Enzyme takes the
# others. Mostly functions of Julia's own. They were picked by hand, so the counts are no share of
# what real kernels call; for those see `census.jl`.
#
#   julia --project=<env> single_calls.jl
#   CALLS='prod|sort|mean' julia --project=<env> single_calls.jl
#
# `<env>` has what `Project.toml` in this directory lists. `CALLS` is a regular expression: only the
# calls it is found in run. One line for each call:
#
#   RIGHT    the value and the slopes are those of plain Julia
#   WRONG    they are not; the command then ends with an error
#   REFUSED  a `GradientError`, with its text
#   BROKEN   any other error
#
# and after it what Enzyme does with the same kernel: `right`, `wrong` or `refuses`. The slopes are
# compared with differences of the call in plain Julia, at one point.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
import Enzyme

"What the calls can name."
module Called
using ReactiveKernels, LinearAlgebra
using Statistics: mean, var, std, median, quantile, cov, cor, varm, stdm, middle
using LogExpFunctions: logsumexp, softmax

horner(t, c) = evalpoly(t, c)
function by_simd(z)
    s = 0.0
    @simd for i in eachindex(z)
        s += z[i]^2
    end
    s
end
function by_simd_in_bounds(z)
    s = zero(eltype(z))
    @inbounds @simd for i in 1:length(z)
        s += z[i] * i
    end
    s
end
function walks(z, m)
    y = similar(z)
    y[1] = z[1]
    for i in 2:length(z)
        y[i] = m * y[i-1] + z[i]
    end
    return y
end
function lower_of(z)
    L = zeros(2, 2)
    k = 1
    for j in 1:2, i in j:2
        L[i, j] = z[k]
        k += 1
    end
    L
end
function by_column(X, z)
    s = 0.0
    for j in axes(X, 2), i in axes(X, 1)
        s += X[i, j] * z[j]
    end
    s
end
function twice_deep(z)
    s = 0.0
    for i in 1:2
        s += by_simd(z) * i
    end
    s
end
const X = [0.5 1.0 -0.3; 0.2 0.1 2.0]
end

# One call of the vector `q`, and of the matrix `X` above, in each line. Each gives a number.
const CALLS = split(raw"""
prod(q)
prod(abs2, q)
maximum(q)
minimum(q)
maximum(abs, q)
extrema(q)[1]
sum(cumsum(q) .* q)
sum(cumprod(q))
sum(abs2, diff(q))
sum(reverse(q) .* q)
sort(q)[1]
sum(sort(q) .* q)
norm(q)
norm(q, 1)
norm(q, 3)
norm(q, Inf)
dot(q, q)
mean(q)
var(q)
std(q)
median(q)
quantile(q, 0.3)
mean(abs2, q)
cov(q, q .^ 2)
cor(q, q .^ 2)
foldl(+, q)
foldl(*, q)
foldl(-, q)
foldr(-, q)
foldl(-, q; init = q[1])
reduce(+, q)
reduce(*, q)
reduce(max, q)
mapreduce(abs2, +, q)
mapreduce(sin, *, q)
mapfoldl(abs2, -, q)
mapreduce(*, +, q, q)
sum(accumulate(+, q))
sum(accumulate(*, q))
sum(accumulate(max, q))
evalpoly(q[1], (1.0, 2.0, 3.0))
evalpoly(q[1], q)
evalpoly(q[1], [1.0, 2.0, 3.0])
horner(q[1], [1.0, 2.0, 3.0])
horner(q[2], q)
count(>(0), q) * q[1]
findfirst(>(1), q) * q[1]
argmax(q) * q[1]
any(>(1), q) * q[1]
all(>(1), q) * q[1]
issorted(q) * q[1]
q[1]^3
q[1]^(length(q))
Base.power_by_squaring(q[1], 5)
sum(normalize(q) .* q)
sum(kron(q, q))
tr(q * q')
sum(cross(q, q .^ 2) .* q)
logsumexp(q)
sum(softmax(q) .* q)
sum(circshift(q, 1) .* q)
sum(repeat(q, 2))
sum(vcat(q, q) .^ 2)
hypot(q[1], q[2], q[3])
hypot(q...)
sum(triu(X' * X) * q)
logdet(X * X' + q[1]^2 * I)
sum(X * q)
sum(mul!(zeros(2), X, q))
sum(copyto!(zeros(3), q) .* q)
sum(fill!(zeros(3), q[1]))
sum(map!(abs2, zeros(3), q))
sum(lmul!(2.0, copy(q)))
sum(axpy!(2.0, q, copy(q)))
sum(rmul!(copy(q), q[1]))
by_simd(q)
by_simd_in_bounds(q)
sum(walks(q, 0.5))
sum(abs2, walks(q, q[1]))
sum(abs2, lower_of(q))
by_column(X, q)
twice_deep(q)
sum(by_simd.([q[1], q[2]]))
by_simd(view(q, 1:2))
by_simd(q[2:3])
sum(by_simd, eachcol(X .* q[1]))
sum(filter(>(0), q))
sum(unique(q))
sum(q[q .> 0])
sum(append!([1.0], q))
sum(push!([1.0], q[1]))
sum(insert!(copy(q), 1, q[2]))
sum(partialsort(q, 2))
sum(collect(q))
sum(Iterators.map(abs2, q))
sum(abs2(x) for x in q)
prod(x for x in q)
maximum(x^2 for x in q)
sum([x^2 for x in q])
sum(findmax(q)[1])
sum(clamp.(q, -1, 1))
sum(clamp!(copy(q), -1, 1))
sum(eachindex(q)) * q[1]
sum(sum.(eachcol(X .* q')))
sum(mapslices(sum, X .* q'; dims = 1))
sum(cumsum(X .* q'; dims = 2))
sum(prod(X .* q'; dims = 1))
sum(stack([q, q]))
sum(reduce(vcat, [q, q]))
sum(reduce(hcat, [q, q]))
varm(q, 0.5)
sum([sin(x) * q[1] for x in q])
sum([q[i] * i for i in 1:3])
sum([q[i] * q[j] for i in 1:3, j in 1:2])
sum(map(abs2, q))
sum(map(*, q, q))
sum(map(x -> x^2 * q[1], q))
sum(q[i]^2 for i in 1:3)
sum(q[i]^2 for i in 1:3 if q[i] > 0)
sum(x * y for (x, y) in zip(q, q))
sum(map(1:3) do i; q[i] * i; end)
prod(1 .+ q)
sum(broadcast(*, q, 2.0))
sum(q .|> abs2)
sum(ntuple(i -> q[i]^2, 3))
sum((q...,))
sum(x -> x^2 * q[1], q)
maximum(x -> x^2, q)
sum(first(q, 2))
sum(last(q, 2))
first(q) * last(q)
sum(q[end:-1:1] .* q)
sum(q[[1, 3]])
sum(skipmissing(q))
sum(Iterators.take(q, 2))
sum(reinterpret(Float64, q))
sum(reshape(q, 1, 3))
sum(selectdim(X .* q[1], 1, 2))
sum(eachrow(X .* q[1])[1])
sum(sum(r) for r in eachrow(X .* q[1]))
sum([1.0, q[1], q[2]])
sum(rand(3) .* 0 .+ q)
sum(max.(q, 0.1))
sum(ifelse.(q .> 0, q, 2 .* q))
sum(broadcast(q) do x; x^2; end)
stdm(q, 0.5)
middle(q)
sum(rot180(q * q'))
sum(Vector(q))
sum(convert(Vector{Float32}, q))
sum(float.(q))
LinearAlgebra.norm2(q)
LinearAlgebra.generic_norm2(q)
LinearAlgebra.generic_norm1(q)
LinearAlgebra.generic_normp(q, 3)
Base.mapreduce_impl(identity, +, q, 1, 3)
Base.mapreduce_impl(abs2, Base.add_sum, q, 1, 3, 2)
""", '\n'; keepempty = false)

const POINT = [0.5, -0.8, 1.5]

"The slopes of `f` at `q` by central differences of fourth order with the step `h`."
slopes_of(f, q, h) = map(eachindex(q)) do i
    moved(d) = (p = copy(q); p[i] += d; f(p))
    (8 * (moved(h) - moved(-h)) - (moved(2h) - moved(-2h))) / 12h
end
# What `f` gives, or the error it throws.
attempt(f) = try Base.invokelatest(f) catch e; e isa InterruptException ? rethrow() : e end
one_line(e) = first(replace(sprint(showerror, e), r"\s+" => " "), 200)

function single_call(text, q = POINT)
    call = Meta.parse(text)
    f = Core.eval(Called, :(q -> $call))
    kernel = Core.eval(Called, :(@kernel $(gensym(:called))(q::Vector{Float64}) = begin; lp::Float64 = $call; end))
    # A call that rounds to 32 bits needs a step far above their spacing.
    h, tolerance = occursin("Float32", text) ? (0.25, 1e-5) : (1e-4, 1e-8)
    value, slopes = Base.invokelatest(f, copy(q)), slopes_of(p -> Base.invokelatest(f, p), q, h)
    right(given) = isapprox(first(given), value; rtol = 8eps()) && isapprox(last(given), slopes; rtol = tolerance, atol = tolerance / 10)
    ours = attempt(() -> Base.invokelatest(prepare(gradient_kernel(kernel; active = :q, want = :lp)), copy(q)))
    theirs = attempt(() -> Base.invokelatest(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), copy(q)))
    state = ours isa GradientError ? "REFUSED" : ours isa Exception ? "BROKEN" : right(ours) ? "RIGHT" : "WRONG"
    enzyme = theirs isa Exception ? "refuses" : right(theirs) ? "right" : "wrong"
    said = ours isa Exception ? one_line(ours) : state == "WRONG" ? string("gives ", ours, ", true ", (value, slopes)) : ""
    println(rpad(state, 8), " Enzyme ", rpad(enzyme, 7), " ", text, isempty(said) ? "" : " | ", said)
    flush(stdout)
    (; state, enzyme)
end

let wanted = Regex(get(ENV, "CALLS", "")), rows = [single_call(text) for text in CALLS if occursin(wanted, text)]
    counted(state) = count(r -> r.state == state, rows)
    println(length(rows), " calls: ", counted("RIGHT"), " right, ", counted("WRONG"), " wrong, ", counted("REFUSED"), " refused, ", counted("BROKEN"),
        " broken. Enzyme is right in ", count(r -> r.state in ("REFUSED", "BROKEN") && r.enzyme == "right", rows), " of the refused or broken ones, and in ",
        count(r -> r.enzyme == "right", rows), " of all. Enzyme ", pkgversion(Enzyme), " from ", pkgdir(Enzyme), ".")
    counted("WRONG") == 0 || error("a call has a wrong value or slope")
end
