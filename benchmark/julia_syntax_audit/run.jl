include(joinpath(@__DIR__, "harness.jl"))

# Operands: data scalar, vector, square matrix, tall matrix; a sampled scalar,
# vector and matrix. The right-hand list pairs each left operand with a
# conformable and a non-conformable partner.
const LEFT = (:a, :v, :M, :X, :t, :z, :B)
const RIGHT = (:b, :w, :M, :c2, :t, :z, :B)

binary(ops) = [Expr(:call, op, l, r) for op in ops for l in LEFT for r in RIGHT]
dotted(ops) = [Expr(:call, Symbol(".", op), l, r) for op in ops for l in LEFT for r in RIGHT]

const UNARY_OPERANDS = (:a, :v, :M, :X, :t, :z, :B)
unary(fns) = [Expr(:call, f, x) for f in fns for x in UNARY_OPERANDS]
unary_dotted(fns) = [Expr(:., f, Expr(:tuple, x)) for f in fns for x in UNARY_OPERANDS]


# Forms written as source text. Each also runs with its data operands replaced
# by sampled ones (`a` by `t`, `v` by `z`, `M` by `B`), so that the generated
# kernel evaluates it and not only the bind-time evaluation of data.
const SPECIAL = split("""
n / k
n ÷ k
n ^ k
n ^ -1
2 ^ -1
n ^ (-k)
1 / 2
7 % 3
-7 % 3
mod(-7, 3)
2a
2(a + b)
a ^ 2
a ^ 0.5
(-8.0) ^ (1 / 3)
sqrt(-1.0)
log(-1.0)
1 ÷ 0
1 / 0
iv / 2
iv ./ 2
iv .^ 2
iv .^ -1
iv .÷ 2
v'
v' * w
v * w'
w' * M * v
transpose(v) * w
dot(v, w)
v ⋅ w
cross(v, w)
M'
M \\ v
M / M
inv(M)
det(M)
M ^ 2
M ^ -1
M ^ 0.5
exp(M)
log(M)
sqrt(M)
M .^ 2
X' * X
X * c2
X * v
X * X
X'X
v[1]
v[end]
v[2:3]
v[[1, 3]]
v[bv]
v[iv]
M[1, :]
M[:, 1]
M[1:1, :]
M[2, 3]
M[end, end]
M[:]
X[:, 2]
X[2, :]
v[4]
v[0]
v[1.0]
v[n]
v[n - 1]
v[k:n]
length(v)
length(M)
length(X)
size(X)
size(X, 1)
size(X, 2)
ndims(M)
axes(v, 1)
eachindex(v)
lastindex(v)
first(v)
last(v)
sum(v)
sum(M)
sum(M; dims = 1)
sum(M, dims = 2)
sum(abs2, v)
sum(abs, M)
mean(v)
mean(M)
mean(M; dims = 1)
prod(v)
maximum(v)
maximum(M)
minimum(M; dims = 2)
extrema(v)
cumsum(v)
cumsum(M; dims = 1)
cumsum(M)
diff(v)
sort(w)
reverse(v)
std(v)
var(v)
median(v)
norm(v)
norm(M)
any(bv)
all(bv)
count(bv)
sum(bv)
bv + bv
!bv
.!bv
vcat(v, w)
hcat(v, w)
[v; w]
[v w]
[a, b]
[a b]
[a; b]
[a b; b a]
[v, w]
vcat(a, v)
hcat(M, v)
[M v]
[M; v']
zeros(3)
ones(3)
zeros(2, 2)
fill(a, 3)
fill(a, 2, 2)
collect(1:3)
1:3
range(0, 1; length = 3)
(a, b)
(; x = a)
reshape(v, 3, 1)
reshape(M, 9)
vec(M)
repeat(v, 2)
Diagonal(v)
diagm(v)
a < b
a < b < 2
a == 1.5
v == w
v == v
v .== w
a ≈ 1.5
isnan(a)
isfinite(a)
a > 0 ? a : b
a > 0 && b > 0
a > 0 || b
a > 0 && b
ifelse(a > 0, a, b)
ifelse(v .> 1, 1, 0)
ifelse.(v .> 1, 1.0, 0.0)
v > 1
v .> 1
min(a, b)
max(v, w)
max.(v, w)
clamp(a, 0, 1)
clamp.(v, 0, 1)
abs(b)
sign(b)
round(a)
round(Int, a)
floor(Int, a)
Int(a)
Int(n)
float(n)
convert(Float64, n)
π
pi * a
ℯ
Inf
NaN
1e3
0x10
1 // 2
im
1.5f0
big(1)
'c'
"s"
:sym
nothing
missing
true
map(x -> x ^ 2, v)
map(exp, v)
broadcast(exp, v)
[x ^ 2 for x in v]
sum(x ^ 2 for x in v)
(x -> x + 1)(a)
let y = a; y + 1 end
begin a; b end
v .+ w'
v .* w'
v .+ c2
M .+ v
M .+ v'
M .* v
X .* c2
X .* c2'
v .+ a
a .+ v
(a .+ v) .* w
exp.(v) ./ sum(exp.(v))
v .- mean(v)
@. v + w * 2
""", '\n'; keepempty = false)

_swap(ex) = ex === :a ? :t : ex === :v ? :z : ex === :M ? :B :
    ex isa Expr ? Expr(ex.head, map(_swap, ex.args)...) : ex

function special_forms()
    forms = Any[]
    for text in SPECIAL
        ex = Meta.parse(text)
        push!(forms, ex)
        sampled = _swap(ex)
        sampled == ex || push!(forms, sampled)
    end
    forms
end

const GROUPS = Dict{String,Function}(
    "pilot" => () -> Any[:(a + b), :(v + w), :(v * w), :(M * v), :(v + a), :(exp(v)),
        :(exp.(v)), :(M ^ 2), :(v / w), :(v == w), :(t * v), :(z * t), :(M * z),
        :(z + v), :(z * w), :(exp(M)), :(B * z), :(exp(z)), :(v .* w), :(sum(v))],
    "arithmetic" => () -> binary((:+, :-, :*, :/, :\, :^)),
    "comparison" => () -> binary((:(==), :(!=), :<, :<=, :>, :>=)),
    "integer" => () -> Any[Expr(:call, op, l, r) for op in (:%, :÷, :div, :mod, :rem, :min, :max)
        for (l, r) in ((:a, :b), (:n, :k), (:v, :a), (:a, :v), (:v, :w), (:iv, :k), (:t, :a),
            (:z, :a), (:z, :w), (:M, :a))],
    "dotted" => () -> dotted((:+, :*, :/, :^, :(==), :<)),
    "functions" => () -> unary((:exp, :log, :sqrt, :abs, :log1p, :expm1, :tanh, :logistic,
        :sin, :cos, :abs2, :inv, :-, :sign, :floor, :round)),
    "functions_dotted" => () -> unary_dotted((:exp, :log, :sqrt, :abs, :logistic, :sin, :abs2)),
    "reductions" => () -> unary((:sum, :mean, :std, :var, :minimum, :maximum, :length, :prod,
        :cumsum, :size, :norm, :det, :tr, :diag, :vec, :sort, :reverse, :first, :last,
        :transpose, :adjoint, :cumprod, :diff, :extrema, :isempty, :ndims, :eachindex,
        :collect, :copy, :identity, :float, :zero, :one)),
    "special" => special_forms,
)

function main(args)
    name = isempty(args) ? "pilot" : args[1]
    limit = length(args) >= 2 ? parse(Int, args[2]) : typemax(Int)
    names = name == "all" ? sort!([g for g in keys(GROUPS) if g != "pilot"]) : split(name, ',')
    for g in names
        haskey(GROUPS, g) || error("unknown group $g; groups: $(join(sort!(collect(keys(GROUPS))), ", "))")
    end
    for g in names
        run_group(String(g), GROUPS[g](); limit)
    end
end

main(ARGS)
