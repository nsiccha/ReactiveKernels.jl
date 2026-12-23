# Elementwise steps over vectors and the sums over them run as one loop
# (`src/joined_loops.jl`). The reference is `prepare`, which joins nothing.
using ReactiveKernels, MutatingFunctions, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: dot

@kernel joined_density(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) .* q[2]
    lp::Float64 = -sum(abs2, z) / 2 + sum(z) - dot(z, y)
end
@kernel joined_single(q::Vector{Float32}, y::Vector{Float32}) = begin
    z = (y .- q[1]) .* q[2]
    lp::Float32 = -sum(abs2, z) / 2 + sum(z) - dot(z, y)
end
@kernel joined_wrapper(q::Vector{Float64}, y::Vector{Float64}) = begin
    r = (y .- q[1]) ./ exp(q[2])
    lp::Float64 = -sum(ifelse.(abs.(r) .< 1, r .^ 2 ./ 2, abs.(r) .- 0.5)) - length(y) * q[2]
end
# A total that the next loop reads: two loops.
@kernel joined_levels(q::Vector{Float64}, y::Vector{Float64}) = begin
    centred = y .- sum(y) / length(y)
    scaled = centred ./ (q[1] + sum(abs2, centred))
    lp::Float64 = sum(scaled) + sum(abs2, scaled)
end
# An array that something outside the loop reads as well.
@kernel joined_stored(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) .* q[2]
    w = z .* z
    out = (sum(z) + z[2], sum(w), w)
end
@kernel joined_stored_density(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) .* q[2]
    lp::Float64 = sum(z) + 3 * z[2] - sum(abs2, z)
end
# Vectors that broadcasting repeats, and steps of two sizes linked by one of them.
@kernel joined_lengths(a::Vector{Float64}, b::Vector{Float64}, c::Vector{Float64}) = begin
    first_ = a .* c
    second = b .+ c
    alone = c .* c
    out = (sum(first_) + sum(abs2, second), sum(alone), sum(first_ .* 2), second)
end
@kernel joined_dot(a::Vector{Float64}, b::Vector{Float64}) = begin
    z = a .* 2
    out::Float64 = dot(z, b) + sum(z)
end
@kernel joined_mixed(x::Vector{Float32}, k::Vector{Int}, s::Float64) = begin
    z = x .* k
    out = (sum(z), sum(z .* s))
end
@kernel joined_called(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = y .* q[1]
    lp::Float64 = sum(exp.(z)) + sum(z)
end

joined_loops(k) = count("_joined_run", string(code_expr(k)))
close_to(a::Number, b::Number) = isequal(a, b) || isapprox(a, b; rtol = 8 * eps(typeof(b)) * 32)
close_to(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(map(close_to, a, b))
close_to(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(close_to, a, b))
function warm_bytes(f::F, args::Vararg{Any,N}) where {F,N}
    run() = (f(args...); nothing)
    run(); run()
    @allocated run()
end

@testset "joined loops: values" begin
    q, y = [0.3, 0.8], [sin(3i) for i in 1:2500]
    for (kernel, loops) in ((joined_density, 1), (joined_wrapper, 1), (joined_levels, 2),
                            (joined_stored, 1), (joined_stored_density, 1))
        k, reference = prepare_nonallocating(kernel, q, y), prepare(kernel)
        @test joined_loops(k) == loops
        for n in (2500, 1024, 1025, 7, 2)
            v = y[1:n]
            @test close_to(k(q, v), reference(q, v))
        end
        @test warm_bytes(prepare_nonallocating(kernel, q, y), q, y) == 0
    end
    # Values that are not finite, signs of zero, nothing to add up.
    k, reference = prepare_nonallocating(joined_density, q, y), prepare(joined_density)
    for v in ([1.0, NaN, 2.0], [1.0, Inf], [Inf, -Inf], [0.0, -0.0], Float64[])
        @test close_to(k(q, v), reference(q, v))
    end
    k = prepare_nonallocating(joined_called, q, y)
    @test close_to(k(q, y), prepare(joined_called)(q, y))
    q32, y32 = Float32.(q), Float32.(y)
    k = prepare_nonallocating(joined_single, q32, y32)
    @test joined_loops(k) == 1
    @test k(q32, y32) isa Float32 && isapprox(k(q32, y32), prepare(joined_single)(q32, y32); rtol = 1e-4)
    x, i = Float32[1, 2.5, -3], [1, 2, 3]
    k = prepare_nonallocating(joined_mixed, x, i, 0.1)
    @test k(x, i, 0.1) isa Tuple{Float32,Float64} && close_to(k(x, i, 0.1), prepare(joined_mixed)(x, i, 0.1))
end

@testset "joined loops: lengths" begin
    a, b, c = [1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [2.0, 3.0, 4.0, 5.0]
    k, reference = prepare_nonallocating(joined_lengths, a, b, c), prepare(joined_lengths)
    @test joined_loops(k) == 1
    for args in ((a, b, c), (a, b, [2.0]), (a, [1.0, 2.0], [2.0]), ([1.0], b, c), ([1.0], [2.0], [3.0]),
                 (Float64[], b, [2.0]), (Float64[], Float64[], [2.0]), (Float64[], Float64[], Float64[]), (a, b, c))
        @test close_to(k(args...), reference(args...))
    end
    @test_throws DimensionMismatch k(a, b, [1.0, 2.0])
    @test_throws DimensionMismatch k(a, [1.0, 2.0], c)
    # `dot` repeats nothing.
    k = prepare_nonallocating(joined_dot, a, b)
    @test k(a, b) ≈ dot(2a, b) + 2sum(a)
    @test_throws DimensionMismatch k(a, [1.0])
    @test_throws DimensionMismatch k([1.0], a)
end

@testset "joined loops: the previous result is not read" begin
    q, y = [0.3, 0.8], [1.0, 2.0, 3.0]
    k = prepare_nonallocating(joined_stored, q, y)
    k(q, y)
    # The array the kernel returned, passed back as data.
    returned = last(k(q, y))
    expected = prepare(joined_stored)(q, copy(returned))
    @test close_to(k(q, returned), expected)
end

@testset "joined loops: gradients" begin
    q = [0.3, 0.8]
    for kernel in (joined_density, joined_wrapper, joined_levels, joined_stored_density), n in (3, 1500)
        y = [sin(3i) for i in 1:n]
        reference = prepare(kernel; want = :lp)
        k = prepare_nonallocating(kernel, q, y; want = :lp)
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q, y; active = :q)
        g = similar(q)
        value, _ = ad_value_and_gradient!(p, g, q, y)
        @test close_to(value, reference(q, y))
        for i in eachindex(q)
            step = [j == i ? 1e-5 : 0.0 for j in eachindex(q)]
            slope = (reference(q + step, y) - reference(q - step, y)) / 2e-5
            @test isapprox(g[i], slope; rtol = 1e-5, atol = 1e-6)
        end
        gradient!(g, q, y) = (ad_value_and_gradient!(p, g, q, y); nothing)
        @test warm_bytes(gradient!, g, q, y) == 0
    end
end
