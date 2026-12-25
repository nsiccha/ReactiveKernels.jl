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
# A division by one number's exponential, plain and as a unit product.
@kernel joined_divided(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) ./ exp(q[2])
    lp::Float64 = -sum(abs2, z) / 2 + sum(z)
    kept::Vector{Float64} = z
end
@kernel joined_divided_unit(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) ./ (1.0 * exp(q[2]))
    lp::Float64 = -sum(abs2, z) / 2 + sum(z)
    kept::Vector{Float64} = z
end
# Sums that run only sometimes, several times, or after a write.
@kernel joined_guarded(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = 2 .* x
    lp::Float64 = sum(z) + sum(abs2, z) + (length(x) == length(y) ? dot(x, y) : -1.0)
end
@kernel joined_repeated(x::Vector{Float64}, n::Int) = begin
    z = 2 .* x
    lp::Float64 = sum(z) + sum(abs2, z)
    partial = [i * sum(z) + dot(z, x) for i in 1:n]
end
function halve_sum!(z)
    z ./= 2
    sum(z)
end
@kernel joined_written(x::Vector{Float64}) = begin
    z = 2 .* x
    lp::Float64 = sum(z) + sum(abs2, z)
    late::Float64 = begin
        w = copy(z)
        before = sum(w)
        s = 0.0
        for i in eachindex(w)
            w[i] = 0.0
            s += sum(w)
        end
        halve_sum!(w) + s + 100 * before
    end
end
# Read in one arm only.
@kernel joined_in_arm(x::Vector{Float64}, flag::Bool) = begin
    z = 2 .* x
    lp::Float64 = flag ? sum(z) - sum(abs2, z) : 0.0
end
# Base has no sum of `inv` over nothing.
@kernel joined_inverse(x::Vector{Float64}) = begin
    z = 2 .* x
    lp::Float64 = sum(z) + sum(inv, z)
end
# A stored array that repeats a vector of length 1, and one read as a matrix.
@kernel joined_repeats(x::Vector{Float64}, m::Vector{Float64}) = begin
    z = x .- m
    w = 2 .* m
    lp::Float64 = sum(z) + sum(abs2, z) + sum(w) + z[2] * w[1]
end
@kernel joined_reshaped(x::Vector{Float64}) = begin
    z = 2 .* x
    m = reshape(z, 2, :)
    lp::Float64 = sum(z) + sum(abs2, z) + m[1, 2]
end
# Two calls that `==` takes for one.
by_kind(a, ::Int) = a
by_kind(a, ::Float64) = 3a
@kernel joined_two_numbers(x::Vector{Float64}, a::Float64) = begin
    z = x .* by_kind(a, 1) .+ x .* by_kind(a, 1.0)
    lp::Float64 = sum(z) + sum(abs2, z)
end
# Sums beside a call that writes: into another array, and into the one summed.
bump!(z, by) = (z[1] += by; z)
@kernel joined_beside(x::Vector{Float64}) = begin
    z = 2 .* x
    lp::Float64 = sum(abs2, z)
    g::Vector{Float64} = bump!(bump!(copy(x), sum(z)), dot(z, z))
end
@kernel joined_after_write(x::Vector{Float64}) = begin
    z = 2 .* x
    w = 3 .* x
    lp::Float64 = sum(z) + sum(abs2, z)
    late::Float64 = begin
        own = copy(w)
        first(bump!(own, 1.0)) + sum(own)
    end
end
# The number a step multiplies by comes from a call that writes into a copy of another step.
bump_sum!(z) = (z[1] += 1; sum(z))
@kernel joined_writing_step(x::Vector{Float64}) = begin
    z = 2 .* x
    w = x .* bump_sum!(copy(z))
    lp::Float64 = sum(w) + sum(abs2, w) + sum(z)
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

@testset "joined loops: sums that stay where they are" begin
    x, y = [1.0, 2.0, 3.0], [0.5, -1.0, 4.0]
    k, reference = prepare_nonallocating(joined_guarded, x, y), prepare(joined_guarded)
    @test joined_loops(k) == 1
    @test close_to(k(x, y), reference(x, y))
    # The condition keeps `dot` from running, and from throwing.
    @test close_to(k(x, [1.0, 2.0]), reference(x, [1.0, 2.0]))
    k, reference = prepare_nonallocating(joined_repeated, x, 3), prepare(joined_repeated)
    @test joined_loops(k) == 1
    @test close_to(k(x, 3), reference(x, 3)) && close_to(k(x, 0), reference(x, 0))
    k, reference = prepare_nonallocating(joined_in_arm, x, true), prepare(joined_in_arm)
    @test close_to(k(x, true), reference(x, true)) && k(x, false) == 0
    k = prepare_nonallocating(joined_inverse, x)
    @test close_to(k(x), prepare(joined_inverse)(x))
    # Whatever this version of Base throws.
    @test_throws Union{ArgumentError,MethodError} k(Float64[])
    k, reference = prepare_nonallocating(joined_two_numbers, x, 1.5), prepare(joined_two_numbers)
    @test close_to(k(x, 1.5), reference(x, 1.5))
    k, reference = prepare_nonallocating(joined_written, x), prepare(joined_written)
    @test close_to(k(x), reference(x)) && close_to(k(x), reference(x))
end

@testset "joined loops: sums beside a call that writes" begin
    x = [1.0, 2.0, 3.0]
    k, reference = prepare_nonallocating(joined_beside, x), prepare(joined_beside)
    @test joined_loops(k) == 1 && !occursin("dot(", string(code_expr(k)))
    @test close_to(k(x), reference(x)) && close_to(k(x), reference(x))
    for kernel in (joined_after_write, joined_writing_step)
        k, reference = prepare_nonallocating(kernel, x), prepare(kernel)
        @test close_to(k(x), reference(x)) && close_to(k(x), reference(x))
    end
end

@testset "joined loops: stored arrays keep their buffers" begin
    x, m = [1.0, 2.0, 3.0, 4.0], [0.5]
    k, reference = prepare_nonallocating(joined_repeats, x, m), prepare(joined_repeats)
    @test joined_loops(k) == 1
    @test close_to(k(x, m), reference(x, m))
    @test warm_bytes(k, x, m) == 0
    @test close_to(k(x, 2x), reference(x, 2x))
    k, reference = prepare_nonallocating(joined_reshaped, x), prepare(joined_reshaped)
    @test joined_loops(k) == 1
    @test close_to(k(x), reference(x)) && close_to(k(2x), reference(2x))
    @test warm_bytes(k, x) == 0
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

@testset "joined loops: gradients where a vector of length 1 repeats" begin
    x, m = [1.0, 2.0, 3.0, 4.0], [0.5]
    reference = prepare(joined_repeats; want = :lp)
    k = prepare_nonallocating(joined_repeats, x, m; want = :lp)
    for (active, at) in ((:x, x), (:m, m))
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), x, m; active)
        g = similar(at)
        value, _ = ad_value_and_gradient!(p, g, x, m)
        @test close_to(value, reference(x, m))
        for i in eachindex(at)
            moved(h) = (v = copy(at); v[i] += h; active === :x ? reference(v, m) : reference(x, v))
            @test isapprox(g[i], (moved(1e-5) - moved(-1e-5)) / 2e-5; rtol = 1e-5, atol = 1e-6)
        end
        gradient!(g, x, m) = (ad_value_and_gradient!(p, g, x, m); nothing)
        @test warm_bytes(gradient!, g, x, m) == 0
    end
end

# Each row multiplies by `exp(-s)` where that is a normal number, and by two
# halves of it elsewhere: `y / exp(s)` can be an ordinary number there too.
@testset "joined loops: division by an exponential" begin
    exact(q, y) = (big.(y) .- big(q[1])) ./ exp(big(q[2]))
    near(a, e) = (E = Float64(e); isnan(E) ? isnan(a) : E == a || abs(a - e) <= 1e-12 * abs(e) + 4 * floatmin(Float64) * eps())
    scales = [0.0, 1.0, -300.5, 700.0, -700.0, 709.5, -709.5, 720.0, -720.0, 745.5, 1200.0, -1200.0, Inf, -Inf, NaN]
    for kernel in (joined_divided, joined_divided_unit), size in (1e-300, 1.0, 1e300)
        y = [size * sin(3i) for i in 1:5]
        k = prepare_nonallocating(kernel, [0.0, 0.0], y)
        @test joined_loops(k) == 1
        @test all(scales) do s
            q = [size / 3, s]
            setprecision(() -> all(splat(near), zip(last(k(q, y)), exact(q, y))), 2000)
        end
    end
    # The reverse of both loops.
    for s in (0.8, 720.0, -720.0)
        size = s == 0.8 ? 1.0 : s > 0 ? 1e305 : 1e-305
        q, y = [size / 3, s], [size * (2 + sin(3i)) for i in 1:1500]
        k = prepare_nonallocating(joined_divided, q, y; want = :lp)
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q, y; active = :q)
        g = similar(q)
        ad_value_and_gradient!(p, g, q, y)
        z = exact(q, y)
        for (a, e) in zip(g, (sum(z .- 1) / exp(big(s)), sum(z .* (z .- 1))))
            @test isapprox(a, Float64(e); rtol = 1e-9)
        end
        gradient!(g, q, y) = (ad_value_and_gradient!(p, g, q, y); nothing)
        @test warm_bytes(gradient!, g, q, y) == 0
    end
end

# A kernel that a loop calls has a joined loop of its own. Its array still counts
# as its own, so the loop keeps it from one pass to the next.
@kernel joined_child(a::Vector{Float64}, b::Vector{Float64}) = begin
    y = a .- 2 .* b
    s = sum(abs2, a)
end
@kernel joined_child_loop(points::Matrix{Float64}, b::Vector{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            r = joined_child(points[:, k], b)
            r = joined_child(r.y, b)
            out[k] = r.s
        end
        out
    end
end
@testset "joined loops: a kernel that a loop calls" begin
    points, b = [sin(i + 2j) for i in 1:4, j in 1:6], cos.(1:4)
    @test joined_loops(prepare_nonallocating(joined_child, b, b)) == 1
    k = prepare_nonallocating(joined_child_loop, points, b)
    for scale in (1.0, -0.5)
        @test k(scale .* points, b) ≈ [sum(abs2, scale .* p .- 2 .* b) for p in eachcol(points)]
    end
    @test warm_bytes(k, points, b) == 0
end

# A name that takes a second value is not a second name of its first one.
@kernel joined_renamed(x::Vector{Float64}, y::Vector{Float64}, flag::Bool) = begin
    out::Vector{Float64} = begin
        a = x .+ y
        s = sum(a) + sum(abs2, a)
        b = a
        if flag
            b = x
        end
        s .* b
    end
end
@testset "joined loops: a name with two values" begin
    x, y = [sin(3i) for i in 1:40], [cos(2i) for i in 1:40]
    k = prepare_nonallocating(joined_renamed, x, y, true)
    a = x .+ y
    s = sum(a) + sum(abs2, a)
    for (flag, b) in ((true, x), (false, a), (true, x))
        @test k(x, y, flag) ≈ s .* b
    end
end
