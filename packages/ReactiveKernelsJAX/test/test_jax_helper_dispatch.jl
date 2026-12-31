module JAXHelperDispatchTests
using ReactiveKernels, Test
using LinearAlgebra: Transpose
include("jax_python.jl")

@traceable probe(v) = v[1]
probe(v::Vector{Float64}) = v[1] + 10.0
@kernel parity(v) = begin
    y = probe(v)
    return y
end
@traceable through_alias(v) = begin
    w = v
    w isa Vector ? probe(w) : -1.0
end
@kernel supplied(a::Float64, v) = begin
    q = through_alias(v)
    y = a * q
end

@traceable scaled(v) = v[1]
scaled(v::Vector{Float64}; factor = 3.0) = factor * v[1]
@kernel omitted(v::Vector{Float64}) = begin
    y = scaled(v)
end
@kernel prepared(a::Float64, v::Vector{Float64}) = begin
    b = probe(v)
    y = a * b
end

# The positional method wins without keywords. With a keyword Julia calls
# the broader method, even for the same argument type.
@traceable shifted(x; by = 1.0) = x + by
@traceable shifted(x::Float64) = x * x
@kernel both(x::Float64) = begin
    y = shifted(x) + shifted(x; by = 4.0)
end

@traceable twice(x) = x
twice(x::Float64) = 2x
@kernel dotted(v::Vector{Float64}) = begin
    y = sum(twice.(v))
end

plain(x) = x
plain(x::Transpose{<:Any,<:AbstractVector}) = vec(x)
rates(a, b) = plain([-a b; a -b])
@kernel own_methods(a::Float64, b::Float64) = begin
    G = rates(a, b)
    total = G[1, 1] + 2 * G[1, 2] + 3 * G[2, 1]
end
@kernel prepared_matrix(x::Float64, a::Float64, b::Float64) = begin
    G = rates(a, b)
    total = x * G[1, 2]
end
@kernel scaled_columns(x::Float64, v::Vector{Float64}) = begin
    A = hcat(v, v)
    total = sum(plain(x * A + A))
end
@kernel joined_rows(A::AbstractMatrix{Float64}) = begin
    total = size(plain(hcat(A, A)), 1)
end

@testset "Julia dispatch on a computed matrix" begin
    @test jax_source(own_methods; have = (:a, :b), want = :total) isa JAXSource
    # hcat can return a transposed vector. The same input shape can select
    # either method, and JAX cannot distinguish the two representations.
    row = transpose([1.0, 2.0])
    @test plain(hcat(row, row)) isa Vector
    @test plain(hcat(Matrix(row), Matrix(row))) isa Matrix
    @test_throws "which method of `plain`" jax_source(joined_rows; have = (:A,), want = :total)
    rk_jax_test_cases([
        (; name = "literal in a plain helper", kernel = own_methods, args = (2.0, -3.0),
           have = (:a, :b), data = (), want = :total, grad = 2.0),
        (; name = "prepared literal", kernel = prepared_matrix, args = (1.5, 2.0, -3.0),
           have = (:x, :a, :b), data = (:a, :b), want = :total, grad = -3.0),
        [(; name = "computed columns of length $n", kernel = scaled_columns, args = (1.5, ones(n)),
            have = (:x, :v), data = (), want = :total, grad = 2.0 * n) for n in (0, 3, 64)]...,
    ])
end

# A write, a branch and a loop leave an array the type that Julia gave it.
@traceable function written(a, b)
    P = fill(0.0, 2, 2)
    P[1, 1] = a
    P[2, 1] = b
    plain(P)
end
@traceable function zeros_written(a, b)
    P = zeros(2, 2)
    P[1, 1] = a
    P[2, 1] = b
    plain(P)
end
@traceable function zeros_branched(a, b)
    P = zeros(2, 2)
    if b > 0
        P[1, 1] = exp(-a * b)
    end
    P[2, 1] = a * b
    plain(P)
end
@traceable function zeros_looped(a, b)
    P = zeros(2, 2)
    for i in 1:2
        P[i, 1] = a * b^i
    end
    plain(P)
end
@traceable function filled_looped(a, b)
    P = fill(b, 2, 2)
    for i in 1:2
        P[i, 1] = a * P[i, 2]
    end
    plain(P)
end
@traceable function multiplied(a, b)
    P = fill(a, 2, 2)
    for i in 1:3
        P = P * rates(a, b)
    end
    plain(P)
end
@traceable function stored_whole(a, b)
    P = fill(b, 2, 2)
    P .= a .* P
    plain(P)
end
# Loops that only add to or copy into a matrix. The last three are printed as one operation.
@traceable function added_in_loop(a, b)
    P = fill(b, 2, 2)
    v = [a, a * b]
    for i in 1:2
        P[i, 1] += v[i]
    end
    plain(P)
end
@traceable function added_at_index(a, b)
    P = zeros(2, 2)
    v = [a, a * b, b]
    rows = [2, 1, 2]
    for k in 1:3
        P[rows[k], 1] += v[k]
    end
    plain(P)
end
@traceable function copied_in_loop(a, b)
    P = fill(b, 2, 2)
    Q = fill(a * b, 2, 2)
    for i in 1:2, j in 1:2
        P[i, j] = Q[i, j]
    end
    plain(P)
end
@traceable function diagonal_in_loop(a, b)
    P = fill(a * b, 2, 2)
    for i in 1:2
        P[i, i] = 1.0
    end
    plain(P)
end
@traceable first_entry!(P, a) = (P[1, 1] = a; nothing)
@traceable function stored_by_helper(a, b)
    P = fill(b, 2, 2)
    first_entry!(P, a)
    plain(P)
end
filled(a, b) = plain(fill(a * b, 2, 2))
# A `Transpose` of a matrix takes the first method of `plain`, as a matrix does.
turned(a, b) = transpose(rates(a, b))
pick(::typeof(rates), a, b) = turned(a, b)
picked(a, b) = plain(pick(rates, a, b))

const FORMS = (; written, zeros_written, zeros_branched, zeros_looped, filled_looped, multiplied,
                 added_in_loop, added_at_index, copied_in_loop, diagonal_in_loop,
                 stored_whole, stored_by_helper, filled, picked)
for name in keys(FORMS)
    @eval @kernel $(Symbol(:k_, name))(a::Float64, b::Float64) = begin
        P = $name(a, b)
        total = P[1, 1] + 2 * P[2, 1] + 3 * P[1, 2]
    end
    @eval @kernel $(Symbol(:prepared_, name))(x::Float64, a::Float64, b::Float64) = begin
        P = $name(a, b)
        total = x * (P[1, 1] + 2 * P[2, 1] + 3 * P[1, 2])
    end
end

@testset "Julia dispatch on an array that is written to, or that a call gives" begin
    @test turned(1.0, 2.0) isa Transpose{Float64,Matrix{Float64}}
    of(prefix, name) = getfield(@__MODULE__, Symbol(prefix, name))
    rk_jax_test_cases([
        [(; name = "$name at b = $b", kernel = of(:k_, name), args = (0.5, b), have = (:a, :b),
            data = (), want = :total, grad = true) for name in keys(FORMS) for b in (1.5, -1.5)];
        [(; name = "$name of prepared data at b = $b", kernel = of(:prepared_, name), args = (2.0, 0.5, b),
            have = (:x, :a, :b), data = (:a, :b), want = :total, grad = true) for name in keys(FORMS) for b in (1.5, -1.5)]])
end

# Each call of `kind` names the method that it took.
kind(x) = 1.0
kind(x::Transpose{<:Any,<:AbstractVector}) = 2.0
own(x) = 1.0
own(x::Transpose) = 2.0
own(x::SubArray) = 3.0
viewed(a, b) = view(rates(a, b), :, 1:2)
@traceable function replaced(v, n)
    P = fill(0.0, 1, 2)
    s = 0.0
    for i in 1:n
        s += kind(P)
        P = transpose(v)
    end
    s
end
@traceable function replaced_in_one_arm(v, n)
    P = fill(0.0, 1, 2)
    if n > 1
        P = transpose(v)
    else
        P[1, 1] = v[1]
    end
    kind(P)
end
@traceable own_turned(v, n) = n * own(turned(v[1], v[2]))
@traceable own_viewed(v, n) = own(viewed(v[1], v[2]))
@traceable plain_viewed(v, n) = n * sum(plain(viewed(v[1], v[2])))
for name in (:replaced, :replaced_in_one_arm, :own_turned, :own_viewed, :plain_viewed)
    @eval @kernel $(Symbol(:k_, name))(v::Vector{Float64}, n::Int) = (total = $name(v, n))
end

@testset "a call whose method the Julia type of an array decides" begin
    # The first step finds a matrix and the second a transposed vector.
    @test replaced([1.0, 2.0], 2) == 3.0
    @test replaced_in_one_arm([1.0, 2.0], 1) == 1.0 && replaced_in_one_arm([1.0, 2.0], 2) == 2.0
    # Julia has a view here and JAX a matrix, for which another method was written.
    @test own_viewed([1.0, 2.0], 1) == 3.0
    for (kernel, f) in ((k_replaced, "kind"), (k_replaced_in_one_arm, "kind"), (k_own_viewed, "own")),
        data in ((:n,), (:v, :n))
        @test_throws "which method of `$f`" jax_source(kernel; have = (:v, :n), want = :total, data)
    end
    @test own_turned([1.0, 2.0], 1) == 2.0
    rk_jax_test_cases([
        (; name = "the method for a transposed matrix", kernel = k_own_turned, args = ([1.0, 2.0], 3),
           have = (:v, :n), data = (:n,), want = :total, grad = false),
        (; name = "one method for a view and a matrix", kernel = k_plain_viewed, args = ([0.5, 1.5], 3),
           have = (:v, :n), data = (:n,), want = :total, grad = true)])
end

@testset "caller-supplied array types on unannotated ports" begin
    # A graph's inferred type alone cannot distinguish a vector from a view.
    g = Graph()
    a = value!(g, :a, Float64)
    v = value!(g, :v, Vector{Float64})
    q = value!(g, :q, Float64)
    y = value!(g, :y, Float64)
    add!(g, v => q, probe)
    add!(g, (a, q) => y, *)
    p = plan(g; have = (a, v), want = (y,))
    for data in (nothing, (:v,))
        @test_throws "which method of `probe`" jax_source(p; data, types = (; a = Float64))
        @test jax_source(p; data, types = (; v = Vector{Float64})) isa JAXSource
    end
    for (types, data) in (((Float64, Vector{Float64}), nothing),
                          ((; v = Vector{Float64}), (:v,)), (nothing, (; v = [2.0])))
        src = jax_source(supplied; have = (:a, :v), want = :y, types, data)
        if rk_jax_available()
            for x in ([2.0], [-4.0, 3.0])
                got = rk_jax_evaluate(src, :kernel, (2.0, x); prepare = data !== nothing, grad = true)
                @test got.value == 2 * probe(x)
                @test got.grad == probe(x)
            end
        end
    end
end

@testset "jax_source follows Julia dispatch across recorded and plain methods" begin
    for v in ([2.0], [2])
        src = jax_source(parity; have = (:v,), want = :y, types = (; v = typeof(v)))
        if rk_jax_available()
            for jit in (false, true)
                @test rk_jax_evaluate(src, :kernel, (v,); jit).value == probe(v)
            end
        end
    end
    rk_jax_test_cases([
        (; name = "omitted keyword", kernel = omitted, args = ([2.0],), have = (:v,),
           data = (), want = :y, grad = [3.0]),
        (; name = "prepared data", kernel = prepared, args = (0.5, [-3.0, 4.0]), have = (:a, :v),
           data = (:v,), want = :y, grad = 7.0),
        (; name = "both records", kernel = both, args = (2.0,), have = (:x,),
           data = (), want = :y, grad = 5.0),
        (; name = "broadcast", kernel = dotted, args = ([2.0, -3.0],), have = (:v,),
           data = (), want = :y, grad = [2.0, 2.0]),
    ])
end

end
