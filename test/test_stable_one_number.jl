module StableOneNumberTests
# A dotted call around the exponential or logistic of one number: the stable
# form is computed once for all entries, as Julia computes the number once.
# Around the exponential of a matrix, the call reads the matrix function.
using ReactiveKernels, LogExpFunctions, MutatingFunctions, LinearAlgebra, Test

@kernel son_mix(t::Float64, a::Vector{Float64}, b::Vector{Float64}) = begin
    p = logistic(t)
    y = p .* a .+ (1 .- p) .* b
    return y
end
@kernel son_minus(s::Float64, x::Vector{Float64}) = begin
    y = x .* (exp(s) .- 1)
    return y
end
@kernel son_inv(s::Float64, x::Vector{Float64}) = begin
    y = x .* inv.(exp(s))
    return y
end
@kernel son_sqrt(s::Float64, x::Vector{Float64}) = begin
    v = exp(s)
    y = x ./ sqrt.(v)
    return y
end
@kernel son_power(s::Float64, x::Vector{Float64}) = begin
    y = x .* exp(s) .^ -2
    return y
end
@kernel son_log(s::Float64, x::Vector{Float64}) = begin
    p = logistic(s)
    y = x .* log.(p) .+ (1 .- x) .* log1p.(.-p)
    return y
end
@kernel son_log_named(s::Float64, x::Vector{Float64}) = begin
    q = 1 .- logistic(s)
    y = x .* log.(q)
    return y
end
@kernel son_log1p(s::Float64, x::Vector{Float64}) = begin
    y = x .* log1p.(exp(s))
    return y
end
@kernel son_matrix_minus(A::Matrix{Float64}) = begin
    Y = 1 .- exp(A)
    return Y
end
@kernel son_matrix_inv(A::Matrix{Float64}) = begin
    Y = inv.(exp(A))
    return Y
end
@kernel son_matrix_power(A::Matrix{Float64}) = begin
    Y = exp(A) .^ -1
    return Y
end

# A logarithm around the matrix function, and around both kinds at once.
@kernel son_matrix_logs(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    a = log.(1 .+ exp(A))
    b = log.(exp(A) .+ exp(B))
    c = log.(1.0 .* exp(A))
    d = log1p.(-exp(B))
    e = log.(1 .- exp(B))
    q = 1 .- exp(B)
    f = log.(q)
    return a, b, c, d, e, f
end
plain_matrix_logs(A, B) = (log.(1 .+ exp(A)), log.(exp(A) .+ exp(B)), log.(exp(A)), log1p.(-exp(B)),
                           log.(1 .- exp(B)), log.(1 .- exp(B)))
@kernel son_log_add(s::Float64, x::Vector{Float64}) = begin
    y = log.(exp(s) .+ exp.(x))
    return y
end

# The time per entry of a cheap calculation, far below one exponential.
son_best(f, args...) = (f(args...); minimum(@elapsed(f(args...)) for _ in 1:200))
son_plain(t, a, b) = (p = logistic(t); y = similar(a); (@inbounds @simd for i in eachindex(a, b); y[i] = p * a[i] + (1 - p) * b[i]; end); y)

x = collect(range(-2.0, 3.0; length = 1000))
@testset "one number: values" begin
    for s in (-3.0, 0.0, 0.7, 30.0)
        e, p = exp(big(s)), 1 / (1 + exp(-big(s)))
        for (k, want) in (son_minus => x .* (e - 1), son_inv => x ./ e, son_sqrt => x ./ sqrt(e),
                          son_power => x ./ e^2, son_log1p => x .* log(1 + e),
                          son_log => x .* log(p) .+ (1 .- x) .* log(1 - p),
                          son_log_named => x .* log(1 - p))
            @test prepare(k)(s, x) ≈ want rtol = 1e-14
            @test prepare_nonallocating(k, s, x)(s, x) ≈ want rtol = 1e-14
        end
        @test prepare(son_mix)(s, x, 2 .* x) ≈ p .* x .+ (1 - p) .* 2 .* x rtol = 1e-14
    end
end
@testset "the complement of the logistic function" begin
    f(x) = ReactiveKernels._rk_one_minus_of(1, logistic, x)
    for T in (Float32, Float64), x in T.([range(-60, 60; length = 481); 0.0; 80.0])
        want = 1 / (1 + exp(big(x)))
        @test f(x) isa T
        @test abs(f(x) - want) <= 2eps(T) * want
    end
    @test (f(Inf), f(-Inf), f(0.0)) == (0.0, 1.0, 0.5) && isnan(f(NaN))
end
@testset "one number: computed once" begin
    a, b = rand(10_000), rand(10_000)
    k = prepare_nonallocating(son_mix, 0.3, a, b)
    # An exponential for each entry takes more than ten times as long.
    @test son_best(k, 0.3, a, b) < 4 * son_best(son_plain, 0.3, a, b)
end
@testset "a matrix: the matrix exponential" begin
    A = [0.1 0.2; 0.3 -0.1]
    @test prepare(son_matrix_minus)(A) ≈ 1 .- exp(A) rtol = 1e-14
    @test prepare(son_matrix_inv)(A) ≈ inv.(exp(A)) rtol = 1e-14
    @test prepare(son_matrix_power)(A) ≈ exp(A) .^ -1 rtol = 1e-14
    # The entries of `exp(A)` are positive, and those of `exp(B)` below 1.
    A, B = [-1.0 0.2; 0.3 -2.0], [-1.0 0.2; 0.3 -2.0]
    for k in (prepare(son_matrix_logs), prepare_nonallocating(son_matrix_logs, A, B))
        for (have, want) in zip(k(A, B), plain_matrix_logs(A, B))
            @test have ≈ want rtol = 1e-13
        end
    end
    # One number beside a vector keeps the form that does not overflow.
    @test prepare(son_log_add)(900.0, [900.0, 0.0]) ≈ [900 + log(2), 900.0]
end
end
