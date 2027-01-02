# Elementwise steps over vectors and the sums over them run as one loop
# (`src/joined_loops.jl`). The reference is `prepare`, which joins nothing.
using ReactiveKernels, MutatingFunctions, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: dot, I
using ReactiveKernels.LogExpFunctions: logistic, loglogistic
include(joinpath(@__DIR__, "fixtures", "nonallocating_called_ops.jl"))
include(joinpath(@__DIR__, "fixtures", "kept_bytes.jl"))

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
# Only a logarithm reads `s` or `p`: the check of its sizes stands between the step and
# the sum (`_nonalloc_known_checks!`).
@kernel joined_log_scale(q::Vector{Float64}) = begin
    w = 0.5 .+ 0.3 .* q
    s = exp.(w)
    lp::Float64 = sum(log.(s)) - 0.5 * sum(w .^ 2)
end
@kernel joined_log_probability(q::Vector{Float64}) = begin
    eta = 0.5 .+ 2 .* q
    p = logistic.(eta)
    lp::Float64 = sum(log.(p)) - 0.5 * sum(eta .^ 2)
end
@kernel joined_log_of_two(q::Vector{Float64}, b::Vector{Float64}) = begin
    w = 0.5 .+ 0.3 .* q
    s = exp.(w .+ b)
    lp::Float64 = sum(log.(s)) - 0.5 * sum(w .^ 2)
end
# The steps of a block: its locals have the types of the steps alone.
@kernel joined_log_in_block(q::Vector{Float64}, m::Matrix{Float64}) = begin
    eta::Vector{Float64} = m * q
    lp::Float64 = begin
        x = 2 .* eta
        v = begin
            u = x
        end
        s = exp.(v)
        sum(log.(s)) + sum(u)
    end
end
# The types do not say that no entry throws.
@kernel joined_log_of_any(q::Vector{Float64}, b::Vector{Real}) = begin
    w = 0.5 .+ 0.3 .* q
    s = exp.(b)
    lp::Float64 = sum(log.(s)) - 0.5 * sum(w .^ 2)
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
# Undotted sums of arrays, which repeat nothing.
@kernel joined_undotted(a::Vector{Float64}, b::Vector{Float64}, h::Float64) = begin
    z = a + h * b
    w = -(z - b) + a + b
    lp::Float64 = sum(abs2, w) + sum(z)
end
@kernel joined_undotted_stored(a::Vector{Float64}, b::Vector{Float64}, h::Float64) = begin
    z = a - h * b
    y::Vector{Float64} = z + b
end
@kernel joined_undotted_matrix(a::Matrix{Float64}, b::Matrix{Float64}, h::Float64) = begin
    z = a + h * b
    w = -(z - b) + a + b
    lp::Float64 = sum(abs2, w) + sum(z)
end
# `h * I` is no array of entries.
@kernel joined_undotted_diagonal(a::Matrix{Float64}, h::Float64) = begin
    z = a + h * I
    lp::Float64 = sum(abs2, z) + sum(z .* 2)
end
# A logarithm in a step: of data, of a step of the loop before, and of matrices.
@kernel joined_log_sum(q::Vector{Float64}, y::Vector{Float64}, s::Vector{Float64}) = begin
    lp::Float64 = sum(q[1] .* y .- log.(s .+ q[2])) - sum(abs2, q) / 2
end
@kernel joined_logs(q::Vector{Float64}, y::Vector{Float64}, s::Vector{Float64}) = begin
    z = (y .- q[1]) ./ s
    lp::Float64 = sum(-0.5 .* z .^ 2 .- log.(s)) + q[2] * sum(z)
end
@kernel joined_log_of_step(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = (y .- q[1]) .* q[2]
    lp::Float64 = sum(z .* y .- log1p.(z .^ 2)) + sum(abs2, z)
end
@kernel joined_logs_stored(q::Vector{Float64}, y::Vector{Float64}, s::Vector{Float64}) = begin
    rows = (y .- q[1]) .^ 2 .- log.(s .+ q[2])
    lp::Float64 = 2 * sum(rows) + rows[1]
end
@kernel joined_matrix_logs(q::Vector{Float64}, X::Matrix{Float64}, S::Matrix{Float64}) = begin
    Z = (X .- q[1]) ./ S
    lp::Float64 = sum(-0.5 .* Z .^ 2 .- log.(S)) + q[2] * sum(Z)
end
# Steps that stay whole: an `exp`, a function of the author, and one that no other step or sum joins.
@kernel joined_exp_of_step(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = y .* q[1] .+ q[2]
    lp::Float64 = sum(z .* y .- exp.(z)) + sum(abs2, z)
end
own_log(x) = log(x)
@kernel joined_own_log(y::Vector{Float64}, s::Vector{Float64}) = begin
    lp::Float64 = sum(y .- own_log.(s)) + sum(abs2, y)
end
@kernel joined_log_alone(y::Vector{Float64}, s::Vector{Float64}) = begin
    rows::Vector{Float64} = y .- log.(s)
end
@kernel joined_log_beside(y::Vector{Float64}, s::Vector{Float64}, w::Vector{Float64}) = begin
    rows::Vector{Float64} = y .- log.(s)
    lp::Float64 = sum(abs2, w) + sum(w)
    out = (rows, lp)
end
# A value without fields whose author gave it a broadcast of its own, which reverses.
struct TurningStyle <: Base.Broadcast.AbstractArrayStyle{1} end
TurningStyle(::Val{1}) = TurningStyle()
struct Turning end
const TURNING = Turning()
Base.:*(x::Float64, ::Turning) = 2x
Base.:-(::Turning, x::Float64) = 2 - x
Base.broadcastable(t::Turning) = t
Base.axes(::Turning) = ()
Base.ndims(::Type{Turning}) = 0
Base.getindex(t::Turning, I...) = t
Base.Broadcast.BroadcastStyle(::Type{Turning}) = TurningStyle()
Base.similar(bc::Base.Broadcast.Broadcasted{TurningStyle}, ::Type{T}) where {T} = Vector{T}(undef, length(bc))
Base.copy(bc::Base.Broadcast.Broadcasted{TurningStyle}) = [bc[i] for i in reverse(eachindex(bc))]
Base.copyto!(d::Vector{Float64}, bc::Base.Broadcast.Broadcasted{TurningStyle}) = copyto!(d, copy(bc))
@kernel joined_log_turned(y::Vector{Float64}, s::Vector{Float64}) = begin
    a = y .* TURNING .- log.(s)
    lp::Float64 = sum(a .* y) + sum(a)
end
@kernel joined_turned_log(y::Vector{Float64}, s::Vector{Float64}) = begin
    a = TURNING .- log.(s)
    lp::Float64 = sum(a .* y) + sum(a)
end
@kernel joined_log_irrational(y::Vector{Float64}, s::Vector{Float64}) = begin
    lp::Float64 = sum(π .* y .- log.(s ./ ℯ)) + sum(y)
end
# Two steps that may each throw, an undotted sum, and a division by an exponential.
@kernel joined_two_errors(y::Vector{Float64}, s::Vector{Float64}, w::Vector{Float64}) = begin
    a = 2 .* y .- log.(s)
    b = a .+ y .* w
    lp::Float64 = sum(a) + sum(b)
end
@kernel joined_two_errors_turned(y::Vector{Float64}, s::Vector{Float64}, w::Vector{Float64}) = begin
    b = y .* w
    a = b .- log.(s)
    lp::Float64 = sum(a) + sum(b)
end
@kernel joined_log_undotted(y::Vector{Float64}, s::Vector{Float64}, w::Vector{Float64}) = begin
    lp::Float64 = sum(y + w .* log.(s)) + sum(w)
end
@kernel joined_log_divided(y::Vector{Float64}, s::Vector{Float64}, t::Float64) = begin
    lp::Float64 = sum(y .- log.(s ./ exp(t))) + sum(abs2, y)
end

joined_loops(k) = count("_joined_run", string(code_expr(k)))
close_to(a::Number, b::Number) = isequal(a, b) || isapprox(a, b; rtol = 8 * eps(typeof(b)) * 32)
close_to(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(map(close_to, a, b))
close_to(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(close_to, a, b))
wavy_matrix(rows, columns) = Float64[sin(3i + 0.7j) for i in 1:rows, j in 1:columns]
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

@testset "joined loops: undotted sums" begin
    h = 0.75
    for (kernel, shapes) in ((joined_undotted, ((1500,), (1,), (0,))), (joined_undotted_stored, ((1500,), (1,), (0,))),
                             (joined_undotted_matrix, ((40, 50), (1, 1), (3, 0)))), shape in shapes
        a = reshape([sin(3i) for i in 1:prod(shape)], shape)
        b = reshape([cos(2i) for i in 1:prod(shape)], shape)
        k, reference = prepare_nonallocating(kernel, a, b, h), prepare(kernel)
        @test joined_loops(k) == 1
        @test close_to(k(a, b, h), reference(a, b, h))
        @test warm_bytes(prepare_nonallocating(kernel, a, b, h), a, b, h) == 0
    end
    a = [1.0, 2.0, 3.0]
    for kernel in (joined_undotted, joined_undotted_stored)
        k = prepare_nonallocating(kernel, a, a, h)
        for (x, y) in ((a, a[1:2]), (a, [1.0]), ([1.0], a), (Float64[], [1.0]))
            @test_throws DimensionMismatch k(x, y, h)
        end
        @test close_to(k(a, 2a, h), prepare(kernel)(a, 2a, h))
    end
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    k = prepare_nonallocating(joined_undotted_matrix, A, A, h)
    for B in (permutedims(A), A[1:1, :], A[:, 1:1], ones(1, 1))
        @test_throws DimensionMismatch k(A, B, h)
    end
    S = [1.0 2.0; 3.0 4.0]
    k = prepare_nonallocating(joined_undotted_diagonal, S, h)
    @test close_to(k(S, h), prepare(joined_undotted_diagonal)(S, h))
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

@testset "joined loops: a check of sizes between a step and its sum" begin
    questions(k) = count(r"_rw_only_sizes|_rw_skip_logistic", string(code_expr(k)))
    checks(k) = count("_checked_sizes", string(code_expr(k)))
    # The exponential overflows and the probability rounds to 0.
    q = [1.0, -2.0, 3000.0, -3000.0]
    w, eta, b = 0.5 .+ 0.3 .* q, 0.5 .+ 2 .* q, [0.25, 0.5, 1.0, -1.0]
    m = [Float64(i == j) for i in 1:4, j in 1:4]
    for (kernel, args, value, left) in (
            (joined_log_scale, (q,), sum(w) - 0.5 * sum(abs2, w), 0),
            (joined_log_probability, (q,), sum(loglogistic, eta) - 0.5 * sum(abs2, eta), 0),
            (joined_log_in_block, (q, m), 4 * sum(q), 0),
            (joined_log_of_two, (q, b), sum(w .+ b) - 0.5 * sum(abs2, w), 1))
        k = prepare_nonallocating(kernel, args...)
        @test joined_loops(k) == 1 && questions(k) == 0 && checks(k) == left
        @test k(args...) ≈ value && prepare(kernel)(args...) ≈ value
        @test warm_bytes(k, args...) == 0
    end
    k = prepare_nonallocating(joined_log_of_two, q, b)
    for prepared in (k, prepare(joined_log_of_two))
        @test_throws DimensionMismatch prepared(q, b[1:3])
    end
    @test k(q, b) ≈ sum(w .+ b) - 0.5 * sum(abs2, w)
    b = Real[1, 0.5]
    k = prepare_nonallocating(joined_log_of_any, q[1:2], b)
    @test questions(k) == 1
    @test k(q[1:2], b) ≈ 1.5 - 0.5 * sum(abs2, w[1:2])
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

# A declaration that changes the entries of an undotted step: half of each here. The
# sum and the slopes follow the converted array, not the entries of the step.
struct JoinedHalved <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::JoinedHalved) = size(p.data)
Base.getindex(p::JoinedHalved, i::Int) = p.data[i]
Base.convert(::Type{JoinedHalved}, x::Vector{Float64}) = JoinedHalved(x ./ 2)
@kernel joined_converted(q::Vector{Float64}, y::Vector{Float64}) = begin
    p::JoinedHalved = q + y
    lp::Float64 = 2 * sum(p) + sum(q)
end
@testset "joined loops: gradients where a declaration converts a step" begin
    q, y = [0.1, 1.7, -0.6], [0.25, 1.5, 0.7]
    k = prepare_nonallocating(joined_converted, q, y; want = :lp)
    p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q, y; active = :q)
    g = similar(q)
    value, _ = ad_value_and_gradient!(p, g, q, y)
    @test close_to(value, 2 * sum(q) + sum(y))
    @test close_to(g, [2.0, 2.0, 2.0])
end

# A declaration that changes the float type is a step of the loop. The slopes go back
# through it: with `p = 2q + y` and `t = q .* y + 1`, both rounded to `Float32`.
@kernel joined_rounded(q::Vector{Float64}, y::Vector{Float64}) = begin
    u = 2 .* q
    p::Vector{Float32} = u + y
    t::Vector{Float32} = q .* y .+ 1
    lp::Float64 = sum(abs2, p) + sum(t) + sum(q)
end
@testset "joined loops: gradients where a declaration changes the float type" begin
    near(a, b) = isapprox(a, b; rtol = 32eps(Float32))
    for (q, y) in (([0.1, 1.7, -0.6], [0.25, 1.5, 0.7]), ([0.3], [1.25]))
        k = prepare_nonallocating(joined_rounded, q, y; want = :lp)
        @test count("_joined_run!", string(code_expr(k))) == 1
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), q, y; active = :q)
        g = similar(q)
        for scale in (1.0, -2.0)
            value, _ = ad_value_and_gradient!(p, g, scale .* q, y)
            sums = 2scale .* q .+ y
            @test near(value, sum(abs2, sums) + sum(scale .* q .* y .+ 1) + scale * sum(q))
            @test near(g, 4 .* sums .+ y .+ 1)
        end
    end
end

# The same where the conversion joins no loop: cells read it, or it follows a running product.
@kernel rounded_cells(q::Vector{Float64}, y::Vector{Float64}) = begin
    p::Vector{Float32} = q .* y .+ 1
    terms = plate(p, y) do a, b
        a * b
    end
    lp::Float64 = sum(terms)
end
@kernel rounded_log_cells(q::Vector{Float64}, y::Vector{Float64}) = begin
    p::Vector{Float32} = log.(q) .+ 1
    terms = plate(p, y) do a, b
        a * b
    end
    lp::Float64 = sum(terms)
end
@kernel swept_rounded(h::Matrix{Float64}, s::Matrix{Float64}) = begin
    U = cumprod(1 .- h; dims = 2)
    P::Matrix{Float32} = U .* s
    lp::Float64 = sum(abs2, P)
end
@kernel swept_converted(h::Matrix{Float64}, s::Matrix{Float64}) = begin
    U = cumprod(1 .- h; dims = 2)
    P = Float32.(U .* s)
    lp::Float64 = sum(abs2, P)
end
@testset "joined loops: a conversion between float types after a running product" begin
    plain(h, s) = Float32.(cumprod(1 .- h; dims = 2) .* s)
    for kernel in (swept_rounded, swept_converted)
        h, s = abs.(wavy_matrix(5, 4)) ./ 3, wavy_matrix(5, 4)
        k = prepare_nonallocating(kernel, h, s; want = :P)
        for (h, s) in ((h, s), (h[1:2, :], s[1:2, :]), (h[:, 1:1], s[:, 1:1]), (h[1:0, :], s[1:0, :]))
            P = k(h, s)
            @test P isa Matrix{Float32} && P == plain(h, s)
        end
        @test_throws DimensionMismatch k(h, s[:, 1:3])
        @test kept_bytes(k, h, s) == 0
    end
end
@testset "joined loops: gradients where a conversion joins no loop" begin
    near(a, b) = isapprox(a, b; rtol = 64eps(Float32))
    q, y = [0.4, 1.7, 0.6], [0.25, -1.5, 0.7]
    h, s = abs.(wavy_matrix(3, 4)) ./ 3, wavy_matrix(3, 4)
    # With `U` the running products and `P = U .* s`, for the sum of `P .^ 2`.
    function swept(h, s)
        U = cumprod(1 .- h; dims = 2)
        later = reverse(cumsum(reverse(2 .* (U .* s) .^ 2; dims = 2); dims = 2); dims = 2)
        sum(abs2, U .* s), .-later ./ (1 .- h)
    end
    for (kernel, args, expected) in (
            (rounded_cells, (q, y), (q, y) -> (sum((q .* y .+ 1) .* y), y .^ 2)),
            (rounded_log_cells, (q, y), (q, y) -> (sum((log.(q) .+ 1) .* y), y ./ q)),
            (swept_rounded, (h, s), swept), (swept_converted, (h, s), swept))
        k = prepare_nonallocating(kernel, args...; want = :lp)
        active = kernel in (rounded_cells, rounded_log_cells) ? :q : :h
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active)
        g = similar(first(args))
        for scale in (1.0, 0.5)
            at = scale .* first(args)
            value, _ = ad_value_and_gradient!(p, g, at, last(args))
            lp, slopes = expected(at, last(args))
            @test near(value, lp) && near(g, slopes)
        end
        @test kept_bytes(ad_value_and_gradient!, p, g, args...) == 0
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

# Matrices join as vectors do.
@kernel joined_matrix(q::Vector{Float64}, X::Matrix{Float64}) = begin
    z = (X .- q[1]) .* q[2]
    lp::Float64 = -sum(abs2, z) / 2 + sum(z) + sum(z .* X)
end
@kernel joined_matrix_single(q::Vector{Float32}, X::Matrix{Float32}) = begin
    z = (X .- q[1]) .* q[2]
    lp::Float32 = -sum(abs2, z) / 2 + sum(z) + sum(z .* X)
end
@kernel joined_matrix_stored(q::Vector{Float64}, X::Matrix{Float64}) = begin
    z = (X .- q[1]) .* q[2]
    w = z .* z
    out = (sum(z) + z[2, 1], sum(w), w)
end
@kernel joined_matrix_sizes(a::Matrix{Float64}, b::Matrix{Float64}, c::Matrix{Float64}) = begin
    first_ = a .* c
    second = b .+ c
    lp::Float64 = sum(first_) + sum(abs2, second) + sum(first_ .* 2)
    kept::Matrix{Float64} = second
end
# `dot` asks for equal lengths only.
@kernel joined_matrix_dot(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    z = a .* 2
    lp::Float64 = dot(z, b) + sum(z) + sum(abs2, z)
end
# Beside a matrix, a vector spreads over the columns and a row over the rows.
@kernel joined_matrix_spread(X::Matrix{Float64}, v::Vector{Float64}, w::Vector{Float64}) = begin
    z = X .* v .+ w'
    lp::Float64 = sum(z) + sum(abs2, z) + sum(v .* 2) + sum(abs2, v)
end
@kernel joined_matrix_view(X::Matrix{Float64}) = begin
    z = view(X, :, 2:3) .* 2
    lp::Float64 = sum(z) + sum(abs2, z)
end
@kernel joined_matrix_reshaped(X::Matrix{Float64}) = begin
    z = 2 .* X
    v = vec(z)
    lp::Float64 = sum(z) + sum(abs2, z) + v[3]
end
# A running sum along the rows takes its operand and its reader in a row sweep.
# The sum of each row takes the gathered rows; `v` beside them joins its own sum.
@kernel joined_beside_gathered(W::Matrix{Float64}, index::Vector{Int}, w::Vector{Float64}) = begin
    v = w .* 2.0
    rows = W[index, :]
    lp::Float64 = sum(abs2, v) + sum(abs2, vec(sum(rows .* v; dims = 2)))
end
@kernel joined_matrix_swept(X::Matrix{Float64}, b::Float64) = begin
    a = X .* b
    U = cumsum(a; dims = 2)
    W = (U .+ 1) .* b
    beside = X .- b
    lp::Float64 = sum(W) + sum(abs2, W) + sum(beside) + sum(abs2, beside)
end
# A vector read as a matrix beside a matrix: the loop reads the vector's own entries.
@kernel joined_matrix_of_a_vector(v::Vector{Float64}, X::Matrix{Float64}) = begin
    a = reshape(v, 3, :) .* X
    lp::Float64 = sum(a) + sum(abs2, a)
end
# The type of what the helper gives is known only by the name `y`.
@traceable function joined_last_pass(x, n)
    old = copy(x)
    for t in 1:n
        new = zeros(length(x))
        for i in 1:length(x)
            new[i] = old[length(x)+1-i] + x[i]
        end
        old = new
    end
    old
end
@kernel joined_after_a_helper(x::Vector{Float64}, n::Int) = begin
    y = joined_last_pass(x, n)
    lp::Float64 = sum(y .* y)
end
close_to(a::AbstractMatrix, b::AbstractMatrix) = size(a) == size(b) && close_to(vec(a), vec(b))

@testset "joined loops: matrices" begin
    q, X = [0.3, 0.8], wavy_matrix(50, 40)
    for kernel in (joined_matrix, joined_matrix_stored)
        k, reference = prepare_nonallocating(kernel, q, X), prepare(kernel)
        @test joined_loops(k) == 1
        for (rows, columns) in ((50, 40), (32, 32), (1025, 2), (2, 1), (7, 3))
            Y = wavy_matrix(rows, columns)
            @test close_to(k(q, Y), reference(q, Y))
        end
        @test warm_bytes(prepare_nonallocating(kernel, q, X), q, X) == 0
    end
    k, reference = prepare_nonallocating(joined_matrix, q, X), prepare(joined_matrix)
    for Y in ([1.0 NaN; 2.0 3.0], [1.0 Inf], [Inf -Inf], [0.0 -0.0], zeros(0, 4), zeros(4, 0), zeros(0, 0))
        @test close_to(k(q, Y), reference(q, Y))
    end
    q32, X32 = Float32.(q), Float32.(X)
    k = prepare_nonallocating(joined_matrix_single, q32, X32)
    @test joined_loops(k) == 1
    @test k(q32, X32) isa Float32 && isapprox(k(q32, X32), prepare(joined_matrix_single)(q32, X32); rtol = 1e-4)
    k = prepare_nonallocating(joined_matrix_reshaped, X)
    @test joined_loops(k) == 1
    @test close_to(k(X), prepare(joined_matrix_reshaped)(X)) && close_to(k(2X), prepare(joined_matrix_reshaped)(2X))
    @test warm_bytes(k, X) == 0
end

@testset "joined loops: sizes of matrices" begin
    a, b, c = wavy_matrix(3, 4), wavy_matrix(4, 3)', wavy_matrix(3, 4) .+ 2
    b = Matrix(b)
    k, reference = prepare_nonallocating(joined_matrix_sizes, a, b, c), prepare(joined_matrix_sizes)
    @test joined_loops(k) == 1
    one_, row, column, none = fill(2.0, 1, 1), wavy_matrix(1, 4), wavy_matrix(3, 1), zeros(0, 4)
    for args in ((a, b, c), (a, b, one_), (a, b, row), (a, b, column), (row, b, column), (column, row, one_), (one_, one_, one_),
                 (one_, b, c), (none, none, none), (none, row, row), (none, none, one_), (zeros(3, 0), column, column), (a, b, c))
        @test close_to(k(args...), reference(args...))
    end
    # Twelve entries each, but not of one size.
    for args in ((a, b, wavy_matrix(2, 6)), (a, wavy_matrix(2, 6), c), (wavy_matrix(4, 3), b, c), (a, b, wavy_matrix(12, 1)))
        @test_throws DimensionMismatch reference(args...)
        @test_throws DimensionMismatch k(args...)
    end
    k, reference = prepare_nonallocating(joined_matrix_dot, a, c), prepare(joined_matrix_dot)
    @test close_to(k(a, c), reference(a, c)) && close_to(k(a, wavy_matrix(2, 6)), reference(a, wavy_matrix(2, 6)))
    @test_throws DimensionMismatch k(a, wavy_matrix(2, 5))
end

@testset "joined loops: matrices that keep their steps" begin
    X, v, w = wavy_matrix(5, 4), cos.(1:5), sin.(1:4)
    for (kernel, args) in ((joined_matrix_spread, (X, v, w)), (joined_matrix_view, (X,)), (joined_matrix_swept, (X, 0.4)))
        k, reference = prepare_nonallocating(kernel, args...), prepare(kernel)
        @test close_to(k(args...), reference(args...)) && close_to(k(args...), reference(args...))
        @test warm_bytes(k, args...) == 0
    end
    # The sweep takes what the running sum reads and what reads it; the matrix beside it joins.
    k = prepare_nonallocating(joined_matrix_swept, X, 0.4)
    @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(k)) == 1
    @test joined_loops(k) == 2
    args = (wavy_matrix(4, 3), [2, 4, 1, 2, 3], cos.(1.0:5.0))
    k = prepare_nonallocating(joined_beside_gathered, args...)
    @test joined_loops(k) == 1
    @test k(args...) ≈ prepare(joined_beside_gathered)(args...)
end

@testset "joined loops: a view of a vector, and a type known by one name" begin
    X, v = wavy_matrix(3, 4), cos.(1.0:12.0)
    k, reference = prepare_nonallocating(joined_matrix_of_a_vector, v, X), prepare(joined_matrix_of_a_vector)
    @test joined_loops(k) == 1
    @test k(v, X) ≈ reference(v, X) && k(-v, 2 .* X) ≈ reference(-v, 2 .* X)
    @test k(v[1:3], X[:, 1:1]) ≈ reference(v[1:3], X[:, 1:1])
    @test k(v[1:3], X) ≈ reference(v[1:3], X)        # one column repeats
    @test_throws DimensionMismatch k(v[1:6], X)
    @test warm_bytes(k, v, X) == 0
    k = prepare_nonallocating(joined_after_a_helper, [0.3, -0.7, 1.1], 3)
    @test k([0.3, -0.7, 1.1], 3) ≈ prepare(joined_after_a_helper)([0.3, -0.7, 1.1], 3)
end

@testset "joined loops: gradients of matrices" begin
    q = [0.3, 0.8]
    difference(f, x, i) = (moved(h) = (y = copy(x); y[i] += h; f(y)); (moved(1e-5) - moved(-1e-5)) / 2e-5)
    function check(kernel, args; active, at)
        reference = prepare(kernel; want = :lp)
        k = prepare_nonallocating(kernel, args...; want = :lp)
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active)
        g = similar(args[at])
        value, _ = ad_value_and_gradient!(p, g, args...)
        @test close_to(value, reference(args...))
        f(x) = reference(args[1:at-1]..., x, args[at+1:end]...)
        @test all(i -> isapprox(g[i], difference(f, args[at], i); rtol = 1e-5, atol = 1e-6), eachindex(g))
        gradient!(g, args...) = (ad_value_and_gradient!(p, g, args...); nothing)
        @test warm_bytes(gradient!, g, args...) == 0
    end
    for (rows, columns) in ((3, 2), (40, 30))
        check(joined_matrix, (q, wavy_matrix(rows, columns)); active = :q, at = 1)
    end
    check(joined_matrix, (q, wavy_matrix(5, 4)); active = :X, at = 2)
    for (active, at) in ((:a, 1), (:b, 2))
        check(joined_undotted, (cos.(1.0:9.0), sin.(1.0:9.0), 0.75); active, at)
        check(joined_undotted_matrix, (wavy_matrix(3, 4), wavy_matrix(3, 4) .+ 1, 0.75); active, at)
    end
    # A row and a column that repeat.
    a, b = wavy_matrix(3, 4), wavy_matrix(3, 4) .+ 1
    for c in (wavy_matrix(1, 4), wavy_matrix(3, 1)), (active, at) in ((:a, 1), (:c, 3))
        check(joined_matrix_sizes, (a, b, c); active, at)
    end
    # A vector read as a matrix of the other one's size.
    for (active, at) in ((:v, 1), (:X, 2))
        check(joined_matrix_of_a_vector, (cos.(1.0:12.0), wavy_matrix(3, 4)); active, at)
    end
end

# What a call gives, or the type of what it throws.
outcome(f, args...) = try f(args...) catch e; typeof(e) end
same_outcome(a, b) = a isa Type || b isa Type ? a === b : close_to(a, b)

@testset "joined loops: a single logarithmic term across a block boundary" begin
    q = [0.3, 0.5]
    block = ReactiveKernels._JOINED_BLOCK
    y = cos.(1:2block+1)
    s = 2 .+ sin.(1:2block+1)
    k = prepare_nonallocating(joined_log_sum, q, y, s)
    @test joined_loops(k) == 2
    # One preparation runs the logarithms and the sum at every length.
    for n in (2block + 1, 8, block, block + 1, 1, 0, block - 1, 8)
        a, b = y[1:n], s[1:n]
        expected = sum(q[1] .* a .- log.(b .+ q[2])) - sum(abs2, q) / 2
        @test close_to(k(q, a, b), expected)
        @test kept_bytes(k, q, a, b) == 0
    end
    @test k(q, Float64[], [-1.0]) == -sum(abs2, q) / 2
    @test_throws DimensionMismatch k(q, y, [-1.0, 1.0])
    @test_throws DomainError k(q, y, [-1.0])
end

@testset "joined loops: a logarithm in a step runs ahead" begin
    q, y = [0.3, 0.8], [sin(3i) for i in 1:1500]
    s = 1.5 .+ cos.(1:1500)
    for (kernel, loops, args) in ((joined_logs, 2, (q, y, s)), (joined_log_of_step, 3, (q, y)), (joined_logs_stored, 2, (q, y, s)))
        k, reference = prepare_nonallocating(kernel, args...), prepare(kernel)
        @test joined_loops(k) == loops
        # The buffers follow the length, and a length seen before allocates nothing.
        for n in (1500, 1025, 7, 1, 1500)
            some = (q, map(v -> v[1:n], Base.tail(args))...)
            @test close_to(k(some...), reference(some...))
            @test kept_bytes(k, some...) == 0
        end
    end
    # Sizes are checked before a logarithm is taken, and none is taken for no rows.
    k, reference = prepare_nonallocating(joined_logs, q, y, s), prepare(joined_logs)
    a = [1.0, 2.0, 4.0]
    for (v, t) in ((a, [3.0]), ([1.0], a), ([1.0], [2.0]), (Float64[], Float64[]), (Float64[], [2.0]), (Float64[], [-1.0]),
                   ([1.0], Float64[]), (a, [1.0, -1.0, 2.0]), (a, [-1.0]), ([1.0], [2.0, -1.0]), ([1.0, 2.0], [-1.0, 1.0, 1.0]),
                   (a, [0.0, 1.0, 2.0]), (a, [Inf, NaN, 1.0]), (a, a))
        @test same_outcome(outcome(k, q, v, t), outcome(reference, q, v, t))
    end
    @test k(q, Float64[], [-1.0]) === 0.0
    @test_throws DimensionMismatch k(q, [1.0, 2.0], [-1.0, 1.0, 1.0])
    @test_throws DomainError k(q, a, [1.0, -1.0, 2.0])
    X, S = wavy_matrix(50, 40), 2 .+ wavy_matrix(50, 40)
    k, reference = prepare_nonallocating(joined_matrix_logs, q, X, S), prepare(joined_matrix_logs)
    @test joined_loops(k) == 2
    @test close_to(k(q, X, S), reference(q, X, S))
    @test kept_bytes(k, q, X, S) == 0
    A, B = X[1:3, 1:4], S[1:3, 1:4]
    for (V, T) in ((A, B), (A, B[1:1, :]), (A, B[:, 1:1]), (A, fill(2.0, 1, 1)), (A[1:1, :], B), (zeros(0, 4), -B[1:1, :]),
                   (zeros(3, 0), -B[:, 1:1]), (A, -B), (A, -S[1:4, 1:3]), (A, S[1:2, 1:6]))
        @test same_outcome(outcome(k, q, V, T), outcome(reference, q, V, T))
    end
    # The first of two errors in the order written, with every length of the three.
    for kernel in (joined_two_errors, joined_two_errors_turned, joined_log_undotted)
        k, reference = prepare_nonallocating(kernel, a, a, a), prepare(kernel)
        some = (Float64[], [1.0], [-1.0], [1.0, 2.0], [2.0, -1.0])
        @test all(args -> same_outcome(outcome(k, args...), outcome(reference, args...)), Iterators.product(some, some, some))
    end
    k, reference = prepare_nonallocating(joined_log_divided, y, s, 0.5), prepare(joined_log_divided)
    for (v, t, x) in ((y, s, 0.5), (y, s, 750.0), (Float64[], [-1.0], 0.5), (Float64[], [-1.0], 750.0), (a, [-1.0], 750.0))
        @test same_outcome(outcome(k, v, t, x), outcome(reference, v, t, x))
    end
    k = prepare_nonallocating(joined_exp_of_step, q, y)
    @test joined_loops(k) == 1
    @test close_to(k(q, y), prepare(joined_exp_of_step)(q, y))
    for kernel in (joined_own_log, joined_log_alone)
        k = prepare_nonallocating(kernel, y, s)
        @test joined_loops(k) == 0
        @test close_to(k(y, s), prepare(kernel)(y, s))
    end
    # An author's broadcast runs as in plain Julia. Julia's own constants do join.
    for (kernel, plain) in ((joined_log_turned, () -> y .* TURNING .- log.(s)), (joined_turned_log, () -> TURNING .- log.(s)))
        turned = plain()
        @test turned != reverse(turned)
        @test prepare_nonallocating(kernel, y, s)(y, s) ≈ sum(turned .* y) + sum(turned)
    end
    k = prepare_nonallocating(joined_log_irrational, y, s)
    @test joined_loops(k) == 2
    @test close_to(k(y, s), prepare(joined_log_irrational)(y, s))
    k = prepare_nonallocating(joined_log_beside, y, s, a)
    @test joined_loops(k) == 1
    @test close_to(k(y, s, a), prepare(joined_log_beside)(y, s, a))
end

@testset "joined loops: gradients with a logarithm that runs ahead" begin
    function check(kernel, args, active, at; registered_bytes = 0)
        reference = prepare(kernel; want = :lp)
        k = prepare_nonallocating(kernel, args...; want = :lp)
        p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active)
        g = similar(args[at])
        value, _ = ad_value_and_gradient!(p, g, args...)
        @test close_to(value, reference(args...))
        moved(i, h) = (v = copy(args[at]); v[i] += h; reference(args[1:at-1]..., v, args[at+1:end]...))
        @test all(i -> isapprox(g[i], (moved(i, 1e-5) - moved(i, -1e-5)) / 2e-5; rtol = 1e-5, atol = 1e-6), first(eachindex(g), 12))
        bytes = kept_bytes(ad_value_and_gradient!, p, g, args...)
        # Registered Enzyme on Julia 1.12 allocates only for the stored rows
        # below. Keep the two observed counts visible and fail on any other cost.
        if bytes != 0 && bytes == registered_bytes && !isdefined(Enzyme, :dogfood_libenzyme) &&
           v"1.12" <= VERSION < v"1.13-"
            @test_broken bytes == 0
        else
            @test bytes == 0
        end
    end
    q = [0.3, 0.8]
    for (n, registered_bytes) in ((3, 16), (1100, 32))
        y, s = [sin(3i) for i in 1:n], 1.5 .+ cos.(1:n)
        check(joined_log_sum, (q, y, s), :q, 1)
        foreach(((active, at),) -> check(joined_logs, (q, y, s), active, at), ((:q, 1), (:y, 2), (:s, 3)))
        foreach(((active, at),) -> check(joined_log_of_step, (q, y), active, at), ((:q, 1), (:y, 2)))
        check(joined_logs_stored, (q, y, s), :q, 1; registered_bytes)
    end
    # One scale for all rows.
    foreach(((active, at),) -> check(joined_logs, (q, [1.0, 2.0, 4.0], [1.5]), active, at), ((:q, 1), (:s, 3)))
    foreach(((active, at),) -> check(joined_matrix_logs, (q, wavy_matrix(5, 4), 2 .+ wavy_matrix(5, 4)), active, at), ((:q, 1), (:S, 3)))
end

# Which calls join is asked by identity: no `==` and no `hash` of an author's callable
# runs, and one that equals `abs` or `abs2` keeps a loop of its own.
module EqualToJulias
const ASKED = Ref(0)
struct Twice <: Function end
(::Twice)(x) = 2x
struct Unhashed <: Function end
(::Unhashed)(x) = 3x
for (T, f) in ((Twice, abs), (Unhashed, abs2))
    @eval Base.:(==)(::$T, ::typeof($f)) = (ASKED[] += 1; true)
    @eval Base.:(==)(::typeof($f), ::$T) = (ASKED[] += 1; true)
end
Base.hash(::Twice, h::UInt) = (ASKED[] += 1; hash(abs, h))
Base.hash(::Unhashed, ::UInt) = error("the author's `hash` runs")
const twice, unhashed = Twice(), Unhashed()
end
using .EqualToJulias: twice, unhashed
@kernel joined_equal_to_abs(x::Vector{Float64}) = begin
    z = twice.(x) .+ 1
    w = z .* x
    y::Float64 = sum(z) + sum(w)
end
@kernel joined_equal_to_abs2(x::Vector{Float64}) = begin
    z = unhashed.(x) .+ 1
    w = z .* x
    y::Float64 = sum(z) + sum(w) + sum(unhashed, w)
end
@testset "an author's callable that equals one of Julia's" begin
    x = [0.3, -1.2, 2.5, -0.7, 1.1]
    EqualToJulias.ASKED[] = 0
    z = 2 .* x .+ 1
    @test prepare_nonallocating(joined_equal_to_abs, x)(x) ≈ sum(z) + sum(z .* x)
    z = 3 .* x .+ 1
    @test prepare_nonallocating(joined_equal_to_abs2, x)(x) ≈ sum(z) + 4 * sum(z .* x)
    @test EqualToJulias.ASKED[] == 0
end

# Bound rows that repeat, a logarithm of a parameter inside a dotted term, and a
# declaration that converts, whose array the kernel returns: all in one kernel.
@kernel joined_fitted_logs(a::Float64, b::Float64, c::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    mu::Vector{Float32} = a .- b .* log.(x .+ c)
    terms = plate(mu, y) do m, yi
        (yi - m)^2
    end
    lp::Float64 = sum(terms) + sum(mu)
    return lp, mu
end
@testset "joined loops: a converted logarithm of repeated rows that is returned" begin
    for (distinct, copies) in ((40, 30), (5, 2), (7, 1))
        x = repeat([2 + sin(3.0i) for i in 1:distinct], copies)
        y = repeat([cos(7.0i) for i in 1:distinct], copies)
        args = (0.4, 0.7, 1.5)
        kernels = (prepare(joined_fitted_logs; bound = (; x, y)),
                   prepare_nonallocating(joined_fitted_logs, args...; bound = (; x, y)))
        for k in kernels
            p = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active = (:a, :b, :c), retain = (:mu,))
            slopes = (Ref(NaN), Ref(NaN), Ref(NaN))
            # The second call meets what the first one left in its arrays.
            for (a, b, c) in (args, (-0.3, 1.1, 2.5))
                fitted = Float32.(a .- b .* log.(x .+ c))
                weights = 2 .* (fitted .- y) .+ 1
                lp = sum((y .- fitted) .^ 2) + sum(Float64, fitted)
                wanted = (sum(weights), -sum(weights .* log.(x .+ c)), -b * sum(weights ./ (x .+ c)))
                value, mu = k(a, b, c)
                @test value ≈ lp rtol = 1e-5
                @test mu == fitted && eltype(mu) === Float32
                value, _, kept = ad_value_gradient_and_retained!(p, slopes, a, b, c)
                @test value ≈ lp rtol = 1e-5
                @test kept.mu == fitted
                @test all(isapprox.(getindex.(slopes), wanted; rtol = 1e-5))
            end
        end
    end
end
