module StableOneNumberTests
# A dotted call around the exponential or logistic of one number: the stable
# form is computed once for all entries, as Julia computes the number once.
# Around the exponential of a matrix, the call reads the matrix function.
using ReactiveKernels, LogExpFunctions, MutatingFunctions, LinearAlgebra, Test
import ReactiveKernels as RK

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

# A division by it: in place, by a name, of an expression, in sums that share a loop,
# and in a loop.
@kernel son_matrix_divisions(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    E = exp(A)
    named = B ./ E
    placed = 2.0 ./ exp(-B)
    computed = B ./ exp(0.5 .* A)
    around = log.(E ./ exp(0.1 .* B))
    total = sum(B ./ exp(A))
    squares = sum(abs2, named) + sum(named)
    looped::Float64 = begin
        s = exp(A)
        t = 0.0
        for i in 1:2
            t += sum(B ./ s)
        end
        t
    end
    return (named, placed, computed, around, total, squares, looped)
end
plain_matrix_divisions(A, B) = (B ./ exp(A), 2.0 ./ exp(-B), B ./ exp(0.5 .* A), log.(exp(A) ./ exp(0.1 .* B)),
                                sum(B ./ exp(A)), sum(abs2, B ./ exp(A)) + sum(B ./ exp(A)), 2 * sum(B ./ exp(A)))
# With a unit beside it, on either side and with a dot or without.
@kernel son_matrix_units(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    a = B ./ (1.0 * exp(A))
    b = B ./ (exp(A) * 1.0)
    c = B ./ (1.0 .* exp(A))
    d = B ./ (exp(A) .* 1.0)
    e = inv.(1.0 * exp(A))
    f = inv.(exp(A) .* 1.0)
    total = sum(B ./ (1.0 * exp(A)))
    return (a, b, c, d, e, f, total)
end
plain_matrix_units(A, B) = (Q = B ./ exp(A); (Q, Q, Q, Q, inv.(exp(A)), inv.(exp(A)), sum(Q)))
# The same around one number keeps the form that does not overflow.
@kernel son_number_units(s::Float64, x::Vector{Float64}) = begin
    a = x ./ (1.0 * exp(s))
    b = x ./ (exp(s) * 1.0)
    c = x ./ (1.0 .* exp(s))
    d = x ./ (exp(s) .* 1.0)
    e = inv.(1.0 * exp(s))
    f = inv.(exp(s) .* 1.0)
    return (a, b, c, d, e, f)
end
# A matrix function whose value multiplies in its own way, and only from the left.
struct SonRows
    m::Matrix{Float64}
end
Base.exp(r::SonRows) = SonRows(exp(r.m))
Base.:*(r::SonRows, c::Float64) = 2c .* r.m
@kernel son_own_unit(r::SonRows, B::Matrix{Float64}) = begin
    y = B ./ (exp(r) * 1.0)
    return y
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
# A dotted exponential of a vector is one scale per row of the matrix, not a matrix function.
@kernel son_row_scales(Y::Matrix{Float64}, u::Vector{Float64}) = begin
    scale = exp.(u)
    a = Y ./ scale
    b = (Y .- 0.3) ./ exp.(u)
    c = Y ./ (1.0 .* exp.(u))
    d = Y ./ (exp.(u) .* 1.0)
    total = sum(abs2, Y ./ scale)
    return (a, b, c, d, total)
end
plain_row_scales(Y, u) = (Q = Y ./ exp.(u); (Q, (Y .- 0.3) ./ exp.(u), Q, Q, sum(abs2, Q)))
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
@testset "a matrix with one scale per row: $(size(Y)), $(length(u))" for (Y, u) in (
        ([sin(i + 7j) for i in 1:4, j in 1:4], cos.(1:4)), ([sin(i + 7j) for i in 1:4, j in 1:3], cos.(1:4)),
        ([1.0 2.0 3.0], cos.(1:4)), ([1.0 2.0; 3.0 4.0], [0.4]), (zeros(4, 0), cos.(1:4)),
        ([1.0 2.0; 3.0 4.0; 5.0 6.0], [-700.0, 0.0, 700.0]))
    for k in (prepare(son_row_scales), prepare_nonallocating(son_row_scales), prepare_nonallocating(son_row_scales, Y, u))
        for (got, want) in zip(k(Y, u), plain_row_scales(Y, u))
            @test size(got) == size(want) && isapprox(got, want; rtol = 1e-12)
        end
        size(Y, 1) == length(u) && @test_throws DimensionMismatch k(Y, [u; 0.0])
    end
end
@testset "a matrix: the matrix exponential" begin
    A = [0.1 0.2; 0.3 -0.1]
    @test prepare(son_matrix_minus)(A) ≈ 1 .- exp(A) rtol = 1e-14
    @test prepare(son_matrix_inv)(A) ≈ inv.(exp(A)) rtol = 1e-14
    @test prepare(son_matrix_power)(A) ≈ exp(A) .^ -1 rtol = 1e-14
    # The entries of `exp(A)` are positive, and those of `exp(B)` below 1.
    A, B = [-1.0 0.2; 0.3 -2.0], [-1.0 0.2; 0.3 -2.0]
    for (kernel, plain) in ((son_matrix_divisions, plain_matrix_divisions), (son_matrix_units, plain_matrix_units))
        for k in (prepare(kernel), prepare_nonallocating(kernel, A, B))
            for (have, want) in zip(k(A, B), plain(A, B))
                @test have ≈ want rtol = 1e-13
            end
        end
    end
    @test prepare(son_own_unit)(SonRows(A), B) ≈ B ./ (2 .* exp(A)) rtol = 1e-13
    # `exp(-800)` is 0, and the quotient is a number again.
    tiny = 1e-300
    for k in (prepare(son_number_units), prepare_nonallocating(son_number_units, -800.0, [tiny]))
        a, b, c, d, e, f = k(-800.0, [tiny])
        for quotient in (a, b, c, d)
            @test only(quotient) ≈ exp(800 + log(tiny)) rtol = 1e-12
        end
        a, b, c, d, e, f = k(-700.0, [tiny])
        @test only(e) ≈ exp(700) rtol = 1e-12
        @test only(f) ≈ exp(700) rtol = 1e-12
    end
    for k in (prepare(son_matrix_logs), prepare_nonallocating(son_matrix_logs, A, B))
        for (have, want) in zip(k(A, B), plain_matrix_logs(A, B))
            @test have ≈ want rtol = 1e-13
        end
    end
    # One number beside a vector keeps the form that does not overflow.
    @test prepare(son_log_add)(900.0, [900.0, 0.0]) ≈ [900 + log(2), 900.0]
end

@kernel son_matrix_products(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    quotient = B ./ exp(A * B)
    both = log.(exp(A * B) .+ exp.(B))
    inverse = inv.(1.0 .* exp(A * B))
    total = sum(B ./ exp(A * B))
    return quotient, both, inverse, total
end
@testset "a matrix product in the exponential" begin
    A, B = [0.1 0.2; 0.3 -0.1], [1.0 2.0; 3.0 4.0]
    e = exp(A * B)
    for k in (prepare(son_matrix_products), prepare_nonallocating(son_matrix_products, A, B))
        for (have, want) in zip(k(A, B), (B ./ e, log.(e .+ exp.(B)), inv.(e), sum(B ./ e)))
            @test have ≈ want rtol = 1e-13
        end
    end
end
# The program that a source-reading backend translates (`jax_source`) runs in Julia too:
# with the types of its inputs, and where the backend does not know them. `js_source`
# reads the native program (`parts = true`), but not the methods of its broadcasts.
const SON_TYPES = Dict{Symbol,Any}(:A => Matrix{Float64}, :B => Matrix{Float64}, :s => Float64, :x => Vector{Float64},
                                   :q => Vector{Float64}, :p => @NamedTuple{s::Float64})
function son_program(body, names)
    lazy = RK._stable_lazy(RK._stable_view(Meta.parse(body), names, @__MODULE__))
    Expr(:->, Expr(:tuple, names...), Meta.isexpr(lazy, :block) ? lazy : Expr(:block, lazy))
end
son_run(program, args...) = Base.invokelatest(Core.eval(@__MODULE__, program), args...)
son_stable(program; options...) = RK._stable_rewrites(program, (); options...)
son_forms(program) = (son_stable(program),
                      (son_stable(program; parts, asks) for parts in (true, false)
                       for asks in (copy(SON_TYPES), Dict{Symbol,Any}()))...)
son_log_square(p, z) = -p * log1p(z^2)
son_log_square_at(l, p) = -p * log1pexp(2l)
RK._rk_log_abs_form(::typeof(son_log_square)) = son_log_square_at
RK._rk_log_abs_prepare(::typeof(son_log_square), ok, shift, p) = (; ok, shift, p)
RK._rk_log_abs_apply(::typeof(son_log_square), part, x) = son_log_square_at(x + part.shift, part.p)
@testset "a matrix, in the native program and a printer's: $body" for body in (
        "B ./ exp(A)", "begin; E = exp(A); B ./ E; end", "B ./ exp(A * B)", "B ./ (1.0 * exp(A))", "B ./ (exp(A) .* 1.0)",
        "inv.(exp(A))", "inv.(1.0 .* exp(A))", "log.(exp(A))", "log.(1.0 .* exp(A))", "log1p.(exp(A))",
        "log.(1 .+ exp(A))", "log.(exp(A) .+ exp.(B))", "log.(exp(A * B) .+ exp.(B))", "exp(A) .- 1", "1 .- exp(A)",
        "sqrt.(exp(A))", "exp(A) .^ -1", "son_log_square.(0.3, exp(A * B))")
    A, B = [0.1 0.2; 0.3 -0.1], [1.0 2.0; 3.0 4.0]
    program = son_program(body, [:A, :B])
    for stable in son_forms(program)
        @test stable != program
        @test son_run(stable, A, B) ≈ son_run(program, A, B) rtol = 1e-13
    end
end
# The operand of `exp` is computed once, and a name that the body binds again does
# not keep the type of the input.
@testset "one evaluation, and a name bound again: $body" for body in (
        "begin; t = 0.0; y = B ./ exp(begin; t = t + 1.0; end); (y, t); end",
        "begin; t = 0.0; y = B ./ exp(begin; t = t + 1.0; A * t; end); (y, t); end",
        "begin; t = 0.0; y = inv.(1.0 .* exp(begin; t = t + 1.0; A * t; end)); (y, t); end",
        "begin; t = 0.0; y = log.(exp(begin; t = t + 1.0; A * t; end) .+ exp.(B)); (y, t); end",
        "begin; t = 0.0; y = son_log_square.(0.3, exp(begin; t = t + 1.0; A * t; end)); (y, t); end",
        "begin; s = A; (B ./ exp(s), 1.0); end", "(let s = A; B ./ exp(s); end, 1.0)",
        "begin; A = s; (B ./ exp(A), 1.0); end", "(let A = s; B ./ exp(A); end, 1.0)",
        "begin; w = s; for i in 1:2; w = w * A; end; (B ./ exp(w), 1.0); end",
        "begin; (s, r) = (A, 1.0); (B ./ exp(s), r); end", "begin; w = 1.0; (w, r) = (A, 1.0); (B ./ exp(w), r); end",
        "begin; (s, r) = (A, 1.0); p = (s = 0.5,); (B ./ exp(s), r + p.s); end",
        "begin; w = 0.5; (w, r) = (A, 1.0); p = (; w = 0.5); (B ./ exp(w), r + p.w); end",
        "begin; if s < 0; A = 1.0; end; (B ./ exp(A), 1.0); end", "begin; y = B ./ exp(A); A = 1.0; (y, A); end",
        "begin; local w::Any; w = s; w = A; (B ./ exp(w), 1.0); end",
        "(let (; s) = (; s = A); B ./ exp(s); end, 1.0)", "begin; y = B; for s in (A,); y = B ./ exp(s); end; (y, 1.0); end",
        "(map(s -> B ./ exp(s), [A])[1], 1.0)", "([B ./ exp(s) for s in [A]][1], 1.0)",
        "begin; w = something((for i in 1:2; i; end), s); (B ./ exp(w), 1.0); end",
        "begin; w = s; v = w; w = A; (B ./ exp(v), B ./ exp(w), 1.0)[2:3]; end")
    A, B = [0.1 0.2; 0.3 -0.1], [1.0 2.0; 3.0 4.0]
    program = son_program(body, [:A, :B, :s])
    y, t = son_run(program, A, B, 0.7)
    for stable in son_forms(program)
        value, count = son_run(stable, A, B, 0.7)
        @test value ≈ y rtol = 1e-13
        @test count == t
    end
end
# A type can give a property that is not its field, and a product of two matrices runs
# once. (Where a printer does not know the types, it asks by writing the product again.)
struct SonScaled
    s::Float64
end
Base.getproperty(p::SonScaled, name::Symbol) = getfield(p, name) .* [1.0 0.5; 0.0 1.0]
struct SonFactor
    entries::Matrix{Float64}
end
const SON_PRODUCTS = Ref(0)
Base.:*(a::SonFactor, b::SonFactor) = (SON_PRODUCTS[] += 1; a.entries * b.entries)
@testset "a property, and a product that runs once" begin
    B, p = [1.0 2.0; 3.0 4.0], SonScaled(0.3)
    types = Dict{Symbol,Any}(:B => Matrix{Float64}, :p => SonScaled, :P => SonFactor, :Q => SonFactor)
    program = son_program("B ./ exp(p.s)", [:B, :p])
    for parts in (true, false)
        @test son_run(son_stable(program; parts, asks = copy(types)), B, p) ≈ B ./ exp(p.s) rtol = 1e-13
    end
    P, Q = SonFactor([0.1 0.2; 0.3 -0.1]), SonFactor(B)
    for body in ("B ./ exp(P * Q)", "B ./ (2.0 * exp(P * Q))", "inv.(2.0 .* exp(P * Q))", "log.(exp(P * Q) .+ exp.(B))")
        program = son_program(body, [:B, :P, :Q])
        want = son_run(program, B, P, Q)
        for stable in (son_stable(program), son_stable(program; asks = copy(types)),
                       son_stable(program; parts = false, asks = copy(types)))
            SON_PRODUCTS[] = 0
            @test son_run(stable, B, P, Q) ≈ want rtol = 1e-13
            @test SON_PRODUCTS[] == 1
        end
    end
end
# Of a number, the program for a printer is the one without the question about
# matrices, and the stable form holds where `exp(s)` is out of range.
@testset "a number, in the native program and a printer's: $body" for (body, value) in (
        "x ./ exp(s)" => s -> exp(log(1e-300) - s), "x ./ (1.0 .* exp(s))" => s -> exp(log(1e-300) - s),
        "x ./ exp(2s + 1)" => s -> exp(log(1e-300) - (2s + 1)), "x ./ exp(q[1])" => s -> exp(log(1e-300) - s),
        "x ./ exp(p.s)" => s -> exp(log(1e-300) - s), "begin; w = 2s; x ./ exp(w + 1.0); end" => s -> exp(log(1e-300) - (2s + 1)),
        "begin; E = exp(-s); x ./ E; end" => s -> exp(log(1e-300) + s),
        "begin; w = 2s; E = 1.0 .* exp(w + 1.0); x ./ E; end" => s -> exp(log(1e-300) - (2s + 1)),
        "x .* log.(exp(s))" => s -> 1e-300 * s, "begin; q = 1 .- logistic(s); x .* log.(q); end" => s -> 1e-300 * loglogistic(-s))
    program = son_program(body, [:s, :x, :q, :p])
    @test son_stable(program; parts = false, asks = copy(SON_TYPES)) == son_stable(program; parts = false)
    body == "x ./ exp(s)" && @test son_stable(program; asks = copy(SON_TYPES)) == son_stable(program)
    for s in (-800.0, -400.5, 800.0), stable in son_forms(program)
        value(s) < Inf || continue
        @test only(son_run(stable, s, [1e-300], [s, 1.0], (; s))) ≈ value(s) rtol = 1e-11
    end
end

# The scale under a name and a shift beside it, as in a normal density with one scale per row.
# A square matrix of scales under a three-dimensional array: with a dot, `exp` has nothing of
# the matrix exponential there.
@kernel son_shifted_rows(Y::Matrix{Float64}, m::Float64, u::Vector{Float64}) = begin
    sigma = exp.(u)
    Z = (Y .- m) ./ sigma
    total = sum(abs2, Z)
    return (Z, total)
end
@kernel son_shifted_places(Y::Array{Float64,3}, m::Float64, u::Matrix{Float64}) = begin
    sigma = exp.(u)
    Z = (Y .- m) ./ sigma
    total = sum(abs2, Z)
    return (Z, total)
end
@testset "scales under a name: $name" for (name, kernel, Y, u) in (
        ("one per row", son_shifted_rows, [sin(i + 7j) for i in 1:4, j in 1:5], cos.(1:4)),
        ("a square matrix of them", son_shifted_places, [sin(i + 7j + 3k) for i in 1:3, j in 1:3, k in 1:4], [cos(i + 2j) for i in 1:3, j in 1:3]))
    plain = (Y .- 0.3) ./ exp.(u)
    for k in (prepare(kernel), prepare_nonallocating(kernel), prepare_nonallocating(kernel, Y, 0.3, u))
        Z, total = k(Y, 0.3, u)
        @test size(Z) == size(plain) && isapprox(Z, plain; rtol = 1e-14)
        @test total ≈ sum(abs2, plain) rtol = 1e-13
    end
end

# `prepare_into` divides by the exponential of a number in the loop that writes the
# caller's array. That loop reads the exponent entry by entry, so a matrix stays out.
@kernel son_into_plain(x, s) = begin
    y = x ./ exp(s)
end
@kernel son_into_named(x, s) = begin
    e = exp(s)
    y = x ./ e
end
@kernel son_into_unit(x, s) = begin
    y = x ./ (1.0 * exp(s))
end
@kernel son_into_shifted(x, s) = begin
    y = (x .- 1.0) ./ exp(s)
end
@kernel son_into_sum(x, s) = begin
    z = x + x
    y = z ./ exp(s)
end
@testset "prepare_into, a division by the exponential, $name" for (name, kernel, numerator) in (
        ("plain", son_into_plain, x -> x), ("named", son_into_named, x -> x), ("times 1", son_into_unit, x -> x),
        ("of a shifted array", son_into_shifted, x -> x .- 1), ("of an undotted sum", son_into_sum, x -> x + x))
    x = [1.0 2.0; 3.0 4.0]
    for s in ([0.1 0.2; 0.3 0.4], 0.7)
        w = prepare_into(kernel, x, s; want = :y)
        y = fill(NaN, 2, 2)
        @test w(y, x, s) === y
        @test y ≈ numerator(x) ./ exp(s) rtol = 1e-13
        # The loop is what this test is about: a number runs in it.
        s isa Number && name != "times 1" && @test writes_directly(w)
    end
end
end
