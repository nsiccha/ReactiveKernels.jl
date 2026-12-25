# Functions that write into something they are given, and ones that do not. Plain Julia,
# so that `writes_into_operands` can be tried on them without the package.

using LinearAlgebra
const Numbers = Vector{Float64}
const Table = Matrix{Float64}
mutable struct Total
    a::Float64
end
put_one(x, v) = (x[1] = v; 0.0)
put_at(x, k) = (x[k] = 1.0; 0.0)
put_first(x) = put_at(x, 1)
splatted(xs...) = (xs[1][1] = 2.0; 0.0)

# Each is called with an array and a number.
const WRITES = [
    put_one, (x, v) -> put_one(x, v) + 1, (x, v) -> (@inbounds x[1] = v; 0.0), (x, v) -> (x[1] += v; x), (x, v) -> (x[1] = v; length(x)),
    (x, v) -> (x .= x .* v; 0.0), (x, v) -> (fill!(x, v); 0.0), (x, v) -> (copyto!(x, [v]); 0.0), (x, v) -> push!(x, v)[1], (x, v) -> sort!(x)[1],
    (x, v) -> (mul!(x, [v v; v v], copy(x)); 0.0), (x, v) -> (axpy!(v, copy(x), x); 0.0), (x, v) -> (ldiv!(cholesky([1.0 0.0; 0.0 v]), x); 0.0),
    # in a branch, in one pass of a loop, after an error
    (x, v) -> (v > 0 && (x[1] = v); 0.0), (x, v) -> (z = v > 0 ? x : copy(x); z[1] = v; 0.0),
    (x, v) -> (z = copy(x); for k in 1:2; z[1] = v; z = x; end; 0.0), (x, v) -> (z = copy(x); try z = x; sqrt(v) catch; end; z[1] = v; 0.0),
    # under another name, or by a way to the same memory
    (x, v) -> (z = x; z[1] = v; 0.0), (x, v) -> (z = view(x, 1:1); z[1] = v; 0.0), (x, v) -> (z = @view x[1:1]; z[1] = v; 0.0),
    (x, v) -> (z = reshape(x, 1, :); z[1, 1] = v; 0.0), (x, v) -> (z = vec(x); z[1] = v; 0.0), (x, v) -> (z = x'; z[1, 1] = v; 0.0),
    (x, v) -> (z = convert(Numbers, x); z[1] = v; 0.0), (x, v) -> (z = identity(x); z[1] = v; 0.0),
    # held by something new
    (x, v) -> (z = (a = x, b = 1).a; z[1] = v; 0.0), (x, v) -> (z = Ref(x); z[][1] = v; 0.0), (x, v) -> (for z in (x, x); z[1] = v; end; 0.0),
    (x, v) -> (z = [x, x]; z[1][1] = v; 0.0), (x, v) -> (z = copy([x]); z[1][1] = v; 0.0), (x, v) -> (z = collect((x, x)); z[1][1] = v; 0.0),
    (x, v) -> (z = vcat([x], [x]); z[1][1] = v; 0.0), (x, v) -> (z = identity.([x]); z[1][1] = v; 0.0), (x, v) -> (z = Dict(:a => x); z[:a][1] = v; 0.0),
    (x, v) -> (z = first([x]); z[1] = v; 0.0), (x, v) -> (z = sum([x]); z[1] = v; 0.0), (x, v) -> (z = Any[]; push!(z, x); z[1][1] = v; 0.0),
    (x, v) -> (z = ntuple(i -> x, 2); z[1][1] = v; 0.0),
    # by a function that Julia's code calls
    (x, v) -> (foreach(k -> x[k] = v, eachindex(x)); 0.0), (x, v) -> sum(k -> (x[k] = v), eachindex(x)), (x, v) -> (g = () -> (x[1] = v); g(); 0.0),
    (x, v) -> (map(Base.Fix1(put_at, x), 1:2); 0.0), (x, v) -> Base.Fix1(put_at, x)(1), (x, v) -> (put_first ∘ identity)(x),
    (x, v) -> (z = map(identity, [x]); z[1][1] = v; 0.0), (x, v) -> (z = reduce((a, b) -> a, [x]); z[1] = v; 0.0),
    (x, v) -> put_one((x, v)...), (x, v) -> splatted(x, v), (x, v) -> (a = (x, v); splatted(a...))]
const LEAVES = [
    (x, v) -> x[1] * v + sum(x) + dot(x, x) + norm(x), (x, v) -> sum(map((a, b) -> a * b, x, x)) * v, (x, v) -> sum(abs2(a) for a in x),
    (x, v) -> (z = zeros(length(x)); for k in eachindex(x); z[k] = x[k] * v; end; z), (x, v) -> (z = zeros(length(x)); put_one(z, v); sum(z)),
    (x, v) -> (z = copy(x); z[1] = v; sum(z)), (x, v) -> (x = copy(x); x[1] = v; sum(x)), (x, v) -> (z = similar(x); copyto!(z, x); z[1] = v; z),
    (x, v) -> (z = Float64[]; for a in x; push!(z, a); end; z), (x, v) -> sort(x)[1], (x, v) -> (z = copy(x); sort!(z); z[1]),
    (x, v) -> (z = zeros(3); fill!(z, v); z .= z .* 2; append!(z, x); w = view(z, 1:2); w[1] = v; sum(z)),
    (x, v) -> (z = map(a -> a * v, x); z[1] = v; z), (x, v) -> (z = x[1:1]; z[1] = v; z[2:end]), (x, v) -> (m = Total(v); m.a = sum(x); m.a),
    (x, v) -> (z = reshape(copy(x), 1, :); z[1, 1] = 0; sum(z)), (x, v) -> (d = Dict{Int,Float64}(); for (i, a) in pairs(x); d[i] = a; end; sum(values(d))),
    (x, v) -> (z = zeros(2); mul!(z, [v v; v v], x); z), (x, v) -> cholesky(Symmetric([1.0 0.0; 0.0 v])) \ x,
    (x, v) -> [sum(x[x .> k]) for k in 1:2], (x, v) -> try x[1] catch; v end]
from_the_end(x, n) = n == 0 ? 0.0 : x[n] + from_the_end(x, n - 1)
by_a_keyword(v; into) = (into[1] = v; 0.0)
only_a_keyword(v; into) = v + into[1]
adds_up!(m, v) = (m.a = v; 0.0)
