# Statements with loops: against Enzyme, against a central difference, and against a
# formula where there is a short one.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

# Two functions of one maker have one name, and neither a name of its own in a module.
module Twice
using ReactiveKernels
const Pair_ = Tuple{Vector{Float64},Float64}
const fs = let make(a) = x -> a * x
    (; a = make(2.0), b = make(3.0))
end
const KERNELS = Dict{Symbol,KernelSpec}(name => KernelSpec(
    :($name(q::Vector{Float64}, y::Vector{Float64}, z::Vector{ComplexF32}) = begin lp::Float64 = $body end); mod = @__MODULE__, bindings = (; fs))
    for (name, body) in (
        :after => :(begin total = 0.0; for i in eachindex(q); total += q[i] * fs.a(y[i]); end; total + fs.b(y[1]) end),
        :beside => :(begin total = 0.0; for i in eachindex(q); total += q[i] * fs.a(y[i]); end; total * fs.b(y[1]) end),
        :two_loops => :(begin total = 0.0; for i in eachindex(q); total += q[i] * fs.a(y[i]); end; for i in eachindex(q); total += q[i] * fs.b(y[i]); end; total end),
        :overwritten => :(begin x = 2 .* q; e = exp.(x); total = 0.0; for i in eachindex(q); total += sum(log.(e)) * fs.a(y[i]); w = identity(x); w[i] = 3; end; total + q[1] * fs.b(y[1]) end),
        :complex_type => :(begin total = 0.0; for i in eachindex(q); total += q[i] * real(convert(eltype(z), 0.1)); end; total end),
        :tuple_type => :(begin total = 0.0; for i in eachindex(q); p::Pair_ = (view(y, 1:i), q[1]); total += sum(p[1]) * p[2] * q[i]; end; total end)))
# The step of a scan is written twice as well.
KERNELS[:after_scan] = KernelSpec(:(after_scan(q::Vector{Float64}, y::Vector{Float64}, z::Vector{ComplexF32}) = begin
    x = scan(q, y; init = 0) do s, qi, yi
        new = s + qi * fs.a(yi)
        (new, new)
    end
    lp::Float64 = sum(x) + q[1] * fs.b(y[1])
end); mod = @__MODULE__, bindings = (; fs))
end

module LoopKernels
using ReactiveKernels
using ReactiveKernels: rk_log1pexp, _vector_log
using LinearAlgebra: cholesky, Symmetric, I as unit
using LogExpFunctions: logistic
const V, I, M = Vector{Float64}, Vector{Int}, Matrix{Float64}

# --- sums over the passes: value and gradient come from one loop ---

@kernel observed_ar1(q::V, y::V) = begin
    mu = q[1]
    phi = tanh(q[2])
    sigma = exp(q[3])
    lp::Float64 = begin
        s = 0.0
        for t in 2:length(y)
            z = (y[t] - mu - phi * (y[t-1] - mu)) / sigma
            s += -z^2 / 2 - log(sigma)
        end
        s
    end
end
@kernel observed_walk(q::V, y::V) = begin
    sigma = exp(q[1])
    lp::Float64 = begin
        s = -y[1]^2 / 2
        for t in 2:length(y)
            s -= ((y[t] - y[t-1]) / sigma)^2 / 2 + q[1]
        end
        s
    end
end
@kernel squares_only(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += (y[t] / sigma)^2; end; s; end
end
@kernel squares_only32(q::Vector{Float32}, y::Vector{Float32}) = begin
    sigma = q[1]
    lp::Float32 = begin; s = 0f0; for t in 1:length(y); s += (y[t] / sigma)^2; end; s; end
end
@kernel half_squares(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2; end; s; end
end
@kernel half_squares32(q::Vector{Float32}, y::Vector{Float32}) = begin
    sigma = q[1]
    lp::Float32 = begin; s = 0f0; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2; end; s; end
end
@kernel steep_sigma(q::V, y::V) = begin
    sigma = 1e300 * q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2; end; s; end
end
@kernel observed_ar1_32(q::Vector{Float32}, y::Vector{Float32}) = begin
    mu = q[1]
    phi = tanh(q[2])
    sigma = exp(q[3])
    lp::Float32 = begin
        s = 0f0
        for t in 2:length(y)
            z = (y[t] - mu - phi * (y[t-1] - mu)) / sigma
            s += -z^2 / 2 - log(sigma)
        end
        s
    end
end
@kernel square_in_a_branch(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); z = y[t] / sigma; s += z > 0 ? z^2 : z * y[t]; end; s; end
end
@kernel square_and_product(q::V, y::V, w::Float64) = begin
    a = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); v = y[t]; s += a * (v * (v / w)) - v^2; end; s; end
end
@kernel square_and_quotient(q::V, y::V, w::Float64) = begin
    a = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); v = y[t]; s += a * v / w * v - v^2; end; s; end
end
@kernel square_and_quotient32(q::Vector{Float32}, y::Vector{Float32}, w::Float32) = begin
    a = q[1]
    lp::Float32 = begin; s = 0f0; for t in 1:length(y); v = y[t]; s += a * v / w * v - v^2; end; s; end
end
@kernel square_in_exp(q::V, y::V, w::Float64) = begin
    a = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); v = y[t]; s += a * (v * (v / w)) + exp(-v^2); end; s; end
end
@kernel half_squares_two_sizes(q::Vector{Float32}, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2; end; s; end
end
@kernel square_after_start(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 1e12; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2; end; s; end
end
@kernel square_and_log(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(y[t] / sigma)^2 / 2 - log(sigma); end; s; end
end
@kernel square_asked(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); z = y[t] / sigma; s += -z^2 / 2 + (z > 1 ? 1.0 : 0.0); end; s; end
end
@kernel square_handed_on(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; last = 0.0; for t in 1:length(y); z = y[t] / sigma; s += -z^2 / 2 + last; last = z; end; s; end
end
@kernel square_stored(q::V, y::V) = begin
    sigma = q[1]
    zs = begin; out = zeros(length(y)); for t in 1:length(y); z = y[t] / sigma; out[t] = z^2 / 2 + z; end; out; end
    lp::Float64 = -sum(zs)
end
@kernel half_squares_true(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(true * (y[t] / sigma)^2) / 2; end; s; end
end
@kernel half_squares_unsigned(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s -= (y[t] / sigma)^2 / UInt64(2); end; s; end
end
@kernel half_squares_pi(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -(π * (y[t] / sigma)^2) / 2; end; s; end
end
@kernel halves_times(q::V, y::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += -0.5 * (y[t] / sigma)^2; end; s; end
end
@kernel half_squares_in_columns(q::V, Y::M) = begin
    lp::Float64 = begin
        total = 0.0
        for g in 1:size(Y, 2)
            sigma = exp(q[g])
            s = 0.0
            for t in 1:size(Y, 1); s += -(Y[t, g] / sigma)^2 / 2; end
            total += s * q[1]
        end
        total
    end
end
@kernel weighted_ratio(q::V, y::V, w::V) = begin
    sigma = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += w[t] * (y[t] / sigma); end; s; end
end
@kernel weighted_ratio32(q::Vector{Float32}, y::Vector{Float32}, w::Vector{Float32}) = begin
    sigma = q[1]
    lp::Float32 = begin; s = 0f0; for t in 1:length(y); s += w[t] * (y[t] / sigma); end; s; end
end
# The cotangent of the sum depends on the sum, and there are two sums.
@kernel log_of_sum(q::V, y::V) = begin
    s = begin
        s = 1.0
        for t in 1:length(y)
            s += (q[1] - y[t])^2 * exp(q[2])
        end
        s
    end
    lp::Float64 = log(s) + s^2 / 10
end
@kernel log_inside(q::V, y::V) = begin
    lp::Float64 = begin
        s = 1.0
        for t in 1:length(y)
            s += (q[1] - y[t])^2 * exp(q[2])
        end
        log(s) + s^2 / 10
    end
end
@kernel two_sums(q::V, y::V) = begin
    lp::Float64 = begin
        a, b = 1.0, 2.0
        for t in eachindex(y)
            r = y[t] - q[1]
            a += r^2 * q[2]
            b += exp(-r^2)
        end
        a / b
    end
end
@kernel grouped(q::V, group::I, x::V) = begin
    lp::Float64 = begin
        s = 0.0
        for (i, g) in enumerate(group)
            s += log1p(exp(q[g] * x[i] - q[1]))
        end
        s
    end
end

# --- values that go from one pass to the next ---

@kernel latent_ar1(q::V, z::V, y::V) = begin
    phi = tanh(q[2])
    sigma = exp(q[3])
    x = begin
        x = zeros(length(z))
        x[1] = q[1] + sigma * z[1]
        for t in 2:length(z)
            x[t] = q[1] + phi * (x[t-1] - q[1]) + sigma * z[t]
        end
        x
    end
    lp::Float64 = -sum((y .- x) .^ 2) / 2 - sum(z .^ 2) / 2
end
@kernel latent_walk(z::V, y::V) = begin
    lp::Float64 = begin
        x, s = 0.0, 0.0
        for t in eachindex(y)
            x += z[t] / 3
            s -= (y[t] - x)^2 / 2
        end
        s
    end
end
@kernel smoothing(q::V, y::V) = begin
    a = 1 / (1 + exp(-q[1]))
    lp::Float64 = begin
        level = q[2]
        s = 0.0
        for t in 1:length(y)
            s += (y[t] - level)^2 + sin(level)
            level = a * y[t] + (1 - a) * level
        end
        -s
    end
end
@kernel volatility(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        sd = 1.0
        for t in 2:length(y)
            sd = sqrt(exp(q[1]) + 0.2 * (y[t-1] - q[3])^2 + exp(q[2]) * sd^2)
            s -= log(sd) + ((y[t] - q[3]) / sd)^2 / 2
        end
        s
    end
end

# --- entries that are overwritten, and other orders of the passes ---

@kernel over_a_copy(a::Float64, y::V) = begin
    lp::Float64 = begin
        x = copy(y)
        for t in 2:length(y)
            x[t] = a * x[t-1]
        end
        sum(x)
    end
end
@kernel adds_the_last(a::Float64, y::V) = begin
    lp::Float64 = begin
        x = copy(y)
        for t in 2:length(y)
            x[t] = x[t] * x[t] + a * sin(x[t-1])
        end
        sum(x)
    end
end
@kernel repeated_writes(q::V, at::I) = begin
    lp::Float64 = begin
        x = ones(3)
        for t in 1:length(at)
            x[at[t]] = x[at[t]] * q[t] + x[1]^2
        end
        x[1]^2 + 2 * x[2] + sin(x[3])
    end
end
@kernel downwards(q::V, y::V) = begin
    lp::Float64 = begin
        n = length(y)
        x = zeros(n)
        x[n] = q[1]
        for t in n-1:-1:1
            x[t] = q[2] * x[t+1]^2 + y[t]
        end
        x[1] + sum(x)
    end
end
@kernel every_second(q::V, y::V) = begin
    lp::Float64 = begin
        s = q[1]
        for t in 1:2:length(y)
            s = sin(s) * q[2] + y[t]
        end
        s
    end
end
@kernel in_pairs(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for (a, b) in zip(q, y)
            s += (a - b)^2 * s + a
        end
        s
    end
end
@kernel loop_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y)
            inner = 1.0
            for j in 1:length(q)
                inner += exp(q[j] * y[t])
            end
            s += log(inner)
        end
        s
    end
end

# An array that a branch gives, read one entry at a time.
@kernel branch_before(q::V, y::V, flag::Bool) = begin
    lp::Float64 = begin
        x = flag ? 2 .* y : y .* q[1]
        s = 0.0
        for t in 1:length(y)
            s = s * q[2] + sin(x[t])
        end
        s
    end
end

# Several entries of an array that is written before and after.
@kernel reads_several(q::V, at::I) = begin
    lp::Float64 = begin
        x = zeros(4)
        for t in 1:length(at)
            x[at[t]] = q[t]^2 + x[1]
        end
        s = sum(abs2, x[at])
        for t in 1:length(at)
            x[at[t]] = x[at[t]] * q[t]
        end
        s + sum(x)
    end
end

# Two equal arrays of which one is written into.
@kernel equal_arrays(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1] .* y
        b = q[1] .* y
        a[1] = q[2]
        for t in 2:length(y)
            a[t] = a[t] + a[t-1]^2
        end
        sum(sin.(a)) + 3 * sum(b)
    end
end
# The same entry is read twice
# on the way back, with a write between.
@kernel read_after_write(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(2)
        x[1] = q[1]
        x[1] = x[1]^2 * q[2]
        a, b = 0.0, 0.0
        for t in 1:length(y)
            a += y[t] * x[1]
            b += y[t]^2 * q[1]
        end
        a * sin(q[2])^2 * 3 + b * cos(q[1]) * exp(q[2])
    end
end

# --- found by review: each gave a wrong gradient without an error, or could not run ---

@kernel several_entries(q::V, y::V, lo::I, hi::I) = begin
    lp::Float64 = begin
        s = 1.0
        for t in eachindex(lo)
            s += sum(q[lo[t]:hi[t]]) * y[t]
        end
        log(s^2 + 1)
    end
end
@kernel written_after_the_sum(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]
        end
        s = 0.0
        for t in eachindex(y)
            s += x[t]^2
        end
        for t in eachindex(y)
            x[t] = x[t] + q[2]
        end
        for t in eachindex(y)
            s += sin(x[t])
        end
        s
    end
end
@kernel written_around_the_sum(q::V, at::I) = begin
    lp::Float64 = begin
        x = ones(3)
        s = 0.0
        for t in eachindex(at)
            inner = 0.0
            for j in 1:3
                inner += x[j]^2
            end
            s += inner
            x[at[t]] = q[t]
        end
        s
    end
end
@kernel offsets(q::V, y::V, lo::Int) = begin
    lp::Float64 = begin
        x = copy(y)
        s = 0.0
        for (i, t) in enumerate(lo:length(y))
            x[i] = q[1]
            s += x[t]^2
        end
        s
    end
end
@kernel two_results(q::V, x::V, g::I) = begin
    (a, b) = begin
        a, b = 0.0, 0.0
        for t in eachindex(x)
            a += q[g[t]] * x[t]
            b += q[g[t]]^2
        end
        (a, b)
    end
    lp::Float64 = a * b
end
@kernel difference_of_two(q::V, x::V) = begin
    (a, b) = begin
        a, b = 0.0, 0.0
        for t in eachindex(x)
            a += q[1] * x[t]
            b += q[2]^2 * x[t]
        end
        (a, b)
    end
    lp::Float64 = a - b
end
# The outer loop carries a value, so the inner one runs again on the way back.
@kernel inner_runs_again(q::V, y::V) = begin
    lp::Float64 = begin
        level = q[1]
        for t in eachindex(y)
            inner = 1.0
            for j in eachindex(q)
                inner += exp(q[j] * y[t] + level)
            end
            level = tanh(level + log(inner))
        end
        level
    end
end
@kernel branch_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        level = q[1]
        for t in eachindex(y)
            level = y[t] > 0 ? level * q[2] + y[t]^2 : sin(level) - q[1]
        end
        level
    end
end
@kernel assigned_in_branch(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            if y[t] > 0
                s += q[1] * y[t]
            end
        end
        s
    end
end
# Loops in loops. The cotangent of an inner sum is known only on the way back through
# the outer loop, or after what follows the loops.
@kernel sum_over_pairs(A::M, m::V, y::V) = begin
    S = A .* 2.0
    total = begin
        t = 0.0
        for i in 1:length(y), j in 1:length(y)
            t += S[i, j] * y[j] * m[i]^2
        end
        t
    end
    lp::Float64 = total + sum(m)
end
@kernel three(A::M, m::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in 1:length(y)
        for j in 1:length(y)
            for k in 1:length(y)
                t += A[i, j] * y[j] * m[k]^2 * m[i]
            end
        end
    end
    t
end
@kernel three_scaled(A::M, m::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in 1:length(y)
        u = 0.0
        for j in 1:length(y)
            s = 0.0
            for k in 1:length(y)
                s += A[i, k] * y[j] * m[k]^2
            end
            u += s * m[j]
        end
        t += u * m[i]
    end
    t
end
# The inner sum feeds two statements of the outer pass.
@kernel feeds_two(A::M, m::V, y::V) = lp::Float64 = begin
    t, u = 0.0, 0.1
    for i in 1:length(y)
        s = 0.0
        for j in 1:length(y)
            s += A[i, j] * y[j]
        end
        t += s^2 * m[i]
        u = tanh(u * m[i]) + s
    end
    t * u
end
@kernel feeds_state(A::M, m::V, y::V) = lp::Float64 = begin
    u = 0.1
    for i in 1:length(y)
        s = 0.0
        for j in 1:length(y)
            s += A[i, j] * y[j]
        end
        u = u * m[i] + s
    end
    u
end
# What multiplies the sum is computed after the loops.
@kernel scaled_later(A::M, m::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in 1:length(y)
        for j in 1:length(y)
            t += A[i, j] * y[j]
        end
    end
    w = exp(m[1])
    t * w
end
@kernel squared_later(A::M, m::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in 1:length(y)
        for j in 1:length(y)
            t += A[i, j] * y[j]
        end
    end
    t^2
end
# The loops themselves run again and again.
@kernel in_a_third(A::M, m::V, y::V) = lp::Float64 = begin
    r = 0.0
    for k in 1:length(m)
        t = 0.0
        for i in 1:length(y)
            for j in 1:length(y)
                t += A[i, j] * y[j] * m[k]
            end
        end
        r += t^2
    end
    r
end
@kernel state_in_a_third(A::M, m::V, y::V) = lp::Float64 = begin
    r = 0.3
    for k in 1:length(m)
        t = r
        for i in 1:length(y)
            for j in 1:length(y)
                t += A[i, j] * y[j] * m[k]
            end
        end
        r = tanh(t)
    end
    r
end
# The inner loop adds to the gradient on its way forward, the total has a factor that is
# known only after the loops.
for (name, last) in ((:times_first, :(t * q[1])), (:squared_total, :(t * t)), (:exponential_total, :(exp(t))))
    @eval @kernel $name(q::V, y::V) = lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            s = 0.0
            for j in eachindex(q)
                s += q[j] * y[i]
            end
            t += s
        end
        $last
    end
end
@kernel weighted_inner(q::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in eachindex(y)
        w = y[i]^2
        s = 0.0
        for j in eachindex(q)
            s += q[j] * y[i]
        end
        t += s * w
    end
    t * q[1]
end
@kernel three_deep(q::V, y::V) = lp::Float64 = begin
    t = 0.0
    for i in eachindex(y)
        r = 0.0
        for k in eachindex(y)
            s = 0.0
            for j in eachindex(q)
                s += q[j] * y[k]
            end
            r += s
        end
        t += r * y[i]
    end
    t * q[1]
end
@kernel factor_before(q::V, y::V) = lp::Float64 = begin
    a = q[1]
    t = 0.0
    for i in eachindex(y)
        s = 0.0
        for j in eachindex(q)
            s += q[j] * y[i]
        end
        t += s
    end
    t * a
end
@kernel factor_after(q::V, y::V) = begin
    total = begin
        t = 0.0
        for i in eachindex(y)
            s = 0.0
            for j in eachindex(q)
                s += q[j] * y[i]
            end
            t += s
        end
        t
    end
    lp::Float64 = total * q[1]
end

# The innermost loop reads what both loops around it carry.
@kernel reads_two_levels(q::V, y::V) = lp::Float64 = begin
    level = q[1]
    for t in eachindex(y)
        mid = 0.0
        for i in eachindex(q)
            inner = 1.0
            for j in eachindex(q)
                inner += exp(q[j] * y[t] + level + mid)
            end
            mid = tanh(mid + log(inner) * q[i])
        end
        level = tanh(level + mid)
    end
    level
end
# A loop whose first index is a name.
@kernel starts_at_name(q::V, y::V) = lp::Float64 = begin
    x = zeros(length(y))
    k = length(q)
    x[k-1] = q[1]
    for t in k:length(y)
        x[t] = x[t-1]^2 * q[2] + y[t]
    end
    sum(sin.(x))
end

# Shapes of the bench lane: what the inner loop reads is not the input itself, and one
# sum over both loops with nothing or with a function after it.
@kernel of_a_copy(q::V, y::V) = lp::Float64 = begin
    z = q .* q
    s = 0.0
    for i in eachindex(y)
        inner = 0.0
        for j in eachindex(z)
            inner += z[j] * y[i]
        end
        s += inner
    end
    exp(s / 10)
end
@kernel one_sum(q::V, y::V) = lp::Float64 = begin
    s = 0.0
    for i in eachindex(y)
        for j in eachindex(q)
            s += q[j] * y[i]
        end
    end
    s
end
@kernel one_sum_then_function(q::V, y::V) = lp::Float64 = begin
    s = 0.0
    for i in eachindex(y), j in eachindex(q)
        s += (q[j] - y[i])^2
    end
    -s / 2 + log(1 + s)
end
@kernel active_factor(q::V, y::V) = lp::Float64 = begin
    s = 0.0
    for i in eachindex(y)
        inner = 0.0
        for j in eachindex(q)
            inner += q[j]^2 * y[i]
        end
        s += inner
    end
    s * sin(q[1])
end
@kernel function_in_each_pass(q::V, y::V) = lp::Float64 = begin
    s = 0.0
    for i in eachindex(y)
        inner = 1.0
        for j in eachindex(q)
            inner += (q[j] * y[i])^2
        end
        s += log(inner)
    end
    s^2 / 2
end

# The inner loop hands back numbers only, which get the factor afterwards.
@kernel numbers_only(q::V, y::V) = lp::Float64 = begin
    a = q[1]
    c = q[2]
    t = 0.0
    for i in eachindex(y)
        s = 0.0
        for j in eachindex(y)
            s += a * y[j] + c * y[i]
        end
        t += s
    end
    t * q[3]
end

# The sum goes on in both arms, and a loop inside the loop adds to it.
@kernel sum_in_arms(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            if y[t] > 0
                s += log1p(exp(q[1] * y[t]))
            else
                s -= q[2] * y[t]^2
            end
        end
        s
    end
end
@kernel sum_in_loops(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            for j in 1:2
                s += sin(q[j] * y[t])
            end
        end
        s
    end
end
# The arms read the sum itself as well, so that it is no mere sum.
@kernel sum_read_in_arms(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.1
        for t in eachindex(y)
            s = y[t] > 0 ? s + q[1] * y[t] : s + q[2] * s
        end
        s
    end
end
# An index and a condition that the reverse needs again.
@kernel index_again(q::V, y::V) = begin
    lp::Float64 = begin
        x = 0.1
        for t in eachindex(y)
            x = tanh(q[rem(t, 2) + 1] * x + y[t])
        end
        x
    end
end
@kernel condition_again(q::V, y::V) = begin
    lp::Float64 = begin
        x = 0.1
        for t in eachindex(y)
            x = exp(x) > y[t] ? q[1] * x + y[t] : sin(q[2] * x)
        end
        x
    end
end
# What the condition was to be computed from is needed elsewhere too.
@kernel condition_shares(q::V, y::V) = begin
    lp::Float64 = begin
        x = 0.1
        for t in eachindex(y)
            v = 2 * y[t]
            large = v + exp(x) > 1
            w = v + 3
            x = large ? tanh(q[1] * x * w) : sin(q[2] * x)
        end
        x
    end
end
# A slope that goes on as a product, with a difference and beside another reader.
@kernel slope_in_factors(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q[1], 0.0
        for t in eachindex(y)
            r = y[t] - x
            s -= r^2 / 2 - x * y[t]
            x = q[2] * x + q[1]
        end
        s
    end
end
# Two loops write the same entries: what the first one wrote has no part in the sum
# of the second.
@kernel written_twice(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        s = 0.0
        for t in eachindex(y)
            x[t] = sin(q[1] * y[t])
        end
        for t in eachindex(y)
            s += x[t]^2
        end
        for t in eachindex(y)
            x[t] = q[2] * y[t]
        end
        for t in eachindex(y)
            s += x[t] * y[t]
        end
        s
    end
end
@kernel around_the_mean(q::V, y::V) = begin
    phi = tanh(q[2])
    lp::Float64 = begin
        x, s = q[1], 0.0
        for t in eachindex(y)
            x = q[1] + phi * (x - q[1]) + y[t]
            s -= (y[t] - x)^2 / 2
        end
        s
    end
end
# Two branches with one condition. The second one reads an entry that is written between them.
@kernel branch_before_write(q::V, y::V) = begin
    lp::Float64 = begin
        z, s = zeros(length(y)), 0.0
        for t in eachindex(y)
            up = y[t] > 0
            u = q[1] * y[t]
            v = q[2] + y[t]
            s += up ? u : v
            z[t] = y[t]^2
            s += up ? z[t] * q[1] : q[2]
        end
        s
    end
end
@kernel write_before_branches(q::V, y::V) = begin
    lp::Float64 = begin
        z, s = zeros(length(y)), 0.0
        for t in eachindex(y)
            z[t] = y[t]^2
            up = y[t] > 0
            u = q[1] * y[t]
            v = q[2] + y[t]
            s += up ? u : v
            s += up ? z[t] * q[1] : q[2]
        end
        s
    end
end
# What the loop carries is part of the result, so its slope starts as 1.
@kernel carried_result(q::V, y::V) = begin
    phi = tanh(q[2])
    lp::Float64 = begin
        x, s = q[1], 0.0
        for t in eachindex(y)
            x = q[1] + phi * (x - q[1]) + y[t]
            s -= (y[t] - x)^2 / 2
        end
        s + x
    end
end
# Names set in the arms, one of which throws, and a check in every pass.
@kernel checks_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        s, last_one = 0.0, q[2]
        for t in eachindex(y)
            y[t] < 5 || throw(DomainError(y[t], "too large"))
            if y[t] > 0
                last_one = q[1] * y[t] * last_one
            elseif y[t] < -4
                error("too small")
            else
                s -= last_one^2
            end
            y[t] == 4 && error("four")
        end
        s + last_one
    end
end
@kernel checks_inbounds(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        @inbounds for t in eachindex(y)
            y[t] < 5 || throw(DomainError(y[t], "too large"))
            s += q[1] * y[t]
        end
        let a = q[2]
            for t in eachindex(y)
                y[t] > -5 || throw(ArgumentError("too small"))
                s += a
            end
        end
        @inbounds @simd for t in eachindex(y)
            s += q[2] * y[t]^2
        end
        s
    end
end
# Functions with derivatives of their own, one of them of what an earlier pass wrote.
@kernel rules_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        x, level = zeros(length(y)), q[1]
        s = 0.0
        for t in eachindex(y)
            level = rk_log1pexp(level * y[t] + q[2])
            x[t] = rk_log1pexp(level)
            s += x[t] * y[t]
        end
        s + level + sum(rk_log1pexp.(x))
    end
end
# The same call of such a function in every pass, for a number of passes from the data and a written one.
@kernel rule_of_the_same(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            s += _vector_log(q[1]) * y[t]
        end
        for t in 1:3
            s += _vector_log(q[2]) * t
        end
        s
    end
end
@kernel rules_of_the_same(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            s += sum(_vector_log.(q)) * y[t]
        end
        s
    end
end
# A branch reads an entry that no later pass changes.
@kernel branch_reads_earlier(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        x[1] = q[1]
        for t in 2:length(y)
            x[t] = y[t] > 0 ? x[t-1]^2 * q[2] : -x[t-1]
        end
        sum(sin.(x))
    end
end

# These read on the way back what a write has changed by then.
@kernel branch_reads_changed(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(y)
        for t in eachindex(y)
            x[t] = y[t] > 0 ? x[t]^2 * q[1] : -x[t]
        end
        sum(x)
    end
end
@kernel branch_without_loop(q::V, c::Bool) = begin
    lp::Float64 = begin
        x = zeros(2)
        x[1] = q[1]
        v = c ? x[1]^2 : 0.0
        x[1] = v
        sum(x)
    end
end
@kernel inner_reads_changed(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(y)
        for t in eachindex(y)
            inner = 0.0
            for j in eachindex(y)
                inner += exp(q[1] * x[j])
            end
            x[t] = log(inner)
        end
        sum(x)
    end
end
@kernel whole_reads_changed(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]
        end
        s = sum(abs2, x)
        x[1] = q[2]
        s + sum(x)
    end
end
@kernel product_reads_changed(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            x[t] = q[1] * y[t]
        end
        s = sum(x .* q)
        x[1] = q[2]
        s + sum(x)
    end
end
@kernel shares_after_branch(q::V, c::Bool) = begin
    lp::Float64 = begin
        x, y = zeros(2), ones(2)
        v = c ? x : y
        x[1] = q[1]
        sum(v)
    end
end
@kernel shares_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        x, v = zeros(2), y
        for t in 1:2
            v = x
        end
        x[1] = q[1]
        sum(v)
    end
end
@kernel shares_memory(q::V) = begin
    lp::Float64 = begin
        x = zeros(3)
        v = view(x, 1:2)
        x[1] = q[1]
        sum(v)
    end
end

# In Julia `*(A)` is the matrix itself, and `+x` a copy.
@kernel same_matrix(q::V) = begin
    lp::Float64 = begin
        w = zeros(2, 2)
        v = *(w)
        w[1, 2] = q[1] * 3
        sum(v) + q[2]
    end
end
@kernel copied_vector(q::V, y::V) = begin
    lp::Float64 = begin
        w = q .* 2.0
        v = +w
        for t in eachindex(y)
            w[1] = w[1] * y[t]
        end
        sum(abs2, v)
    end
end

# --- whole numbers ---

@kernel counted(theta::Float64, y) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y)
            s += theta * y[t]
        end
        s
    end
end
@kernel counted_twice(theta::Float64, y, z) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y)
            s += theta * y[t] * z[t]
        end
        s
    end
end
@kernel two_sizes(q::Vector{Float32}, y::V) = begin
    mu, sigma = q[1], q[2]
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y)
            s += -((y[t] - mu) / sigma)^2 / 2
        end
        s
    end
end
@kernel small_factor(q::Vector{Float32}, y::V) = begin
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += q[1] * (1e-60 * y[t]); end; s; end
end
@kernel small_divisor(q::Vector{Float32}, y::V) = begin
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += q[1] * (y[t] / 1e-60); end; s; end
end
@kernel small_addend(q::Vector{Float32}, y::V, sigma::Float32) = begin
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += q[1] / sigma * (y[t] + 1e-60); end; s; end
end
@kernel small_total(q::Vector{Float32}, y::V) = begin
    total::Float64 = begin; s = 0.0; for t in 1:length(y); s += q[1] * y[t]; end; s; end
    lp::Float64 = 1e-60 * total
end
@kernel two_shares(q::Vector{Float32}, y::V, z::V) = begin
    w = q[1]
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += (w * y[t] + (1 - w) * z[t]) * 1e-60; end; s; end
end
@kernel two_sizes_of_numbers(mu::Float32, sigma::Float32, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y)
            s += -((y[t] - mu) / sigma)^2 / 2
        end
        s
    end
end
@kernel single(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = begin
        x, s = 0.0f0, 0.0f0
        for t in 1:length(y)
            x = tanh(q[1]) * x + q[2] * y[t]
            s -= (y[t] - x)^2 / 2
        end
        s
    end
end

# --- scans ---

@kernel scan_ar1(q::V, z::V, mu::V, rows::I) = begin
    phi = tanh(q[1])
    x = scan(z, eachindex(z), Ref(mu), Ref(rows); init = q[2]) do carry, zt, t, mu, rows
        new = phi * (carry - mu[rows][t]) + exp(q[3]) * zt + mu[rows][t]
        (new, new)
    end
    lp::Float64 = -sum(x .^ 2) / 2
end
# The way back reads the gathered `sd[rows]` again.
@kernel scan_from_whole(theta::V, y::V) = begin
    x = scan(y, Ref(theta); init = 0, include_init = true) do s, yt, theta
        (s + theta[1] * yt, s * theta[2] + theta[1] * yt)
    end
    lp::Float64 = sum(sin.(x))
end
@kernel scan_gather(sd::V, z::V, rows::I) = begin
    x = scan(z, eachindex(z), Ref(sd), Ref(rows); init = 0.0) do carry, zt, t, sd, rows
        new = 0.5 * carry * sd[rows][t] + zt * sd[rows][t]^2
        (new, new)
    end
    lp::Float64 = -sum(x .^ 2) / 2
end
@kernel scan_walk(q::V, z::V) = begin
    @scan begin
        x[1] = q[1]
        for t in 2:length(z)
            x[t] = x[t-1] + q[2] * z[t]
        end
    end
    lp::Float64 = -sum((x .- z) .^ 2) / 2 + sum(sin.(x))
end
@kernel scan_two(q::V, y::V, z::V) = begin
    x = scan(y, z; init = q[1]) do level, a, b
        new = q[2] * level^2 + a * b
        (new, sin(new) - level)
    end
    lp::Float64 = sum(x) + sum(x .* y)
end
@kernel scan_of_sums(theta::Float64, y) = begin
    total = scan(y; init = 0.0) do s, yt
        (s + theta * yt, s)
    end
    lp::Float64 = sum(total)
end

# --- refused ---

@kernel while_loop(q::V) = begin
    lp::Float64 = begin
        s = q[1]
        while s < 10
            s = 2 * s + 1
        end
        s
    end
end
@kernel stops_early(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(q)
            s > 3 && break
            s += q[t]
        end
        s
    end
end
@kernel counted_by_input(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:round(Int, q[1])
            s += q[2]
        end
        s
    end
end
@kernel counts_entries(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for i in findall(q .> 0.5)
            s += q[i]
        end
        s
    end
end
@kernel skips(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(q)
            q[t] > 0 || continue
            s += q[t]
        end
        s
    end
end
@kernel carried_array(q::V) = begin
    lp::Float64 = begin
        x = [q[1], q[2]]
        for t in 1:3
            x = x .* q[1]
        end
        sum(x)
    end
end
@kernel write_in_branch(q::V, y::V) = begin
    lp::Float64 = begin
        x = zeros(length(y))
        for t in eachindex(y)
            if y[t] > 0
                x[t] = q[1]
            end
        end
        sum(x)
    end
end
@kernel loop_in_branch(q::V, c::Bool) = begin
    lp::Float64 = begin
        v = if c
            s = 0.0
            for t in eachindex(q)
                s += q[t]
            end
            s
        else
            0.0
        end
        v
    end
end
@kernel chosen_by_input(q::V) = begin
    lp::Float64 = begin
        n = q[1] > 0 ? 3 : 5
        s = 0.0
        for t in 1:n
            s += q[2]
        end
        s
    end
end
# A loop over an array that moves, whose size does not.
@kernel over_a_dotted_array(q::V, x::V) = begin
    mu = q[1] .+ q[2] .* x
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += sin(mu[i]) * x[i]
        end
        s
    end
end
@kernel up_to_its_length(q::V, x::V) = begin
    mu = q[1] .+ q[2] .* x
    lp::Float64 = begin
        s = 0.0
        for i in 1:length(mu)
            s += mu[i]^2
        end
        s
    end
end
@kernel up_to_its_columns(q::V, x::V) = begin
    A = (x .* x') .* q[1] .+ q[2]
    lp::Float64 = begin
        s = 0.0
        for j in 1:size(A, 2)
            s += A[1, j]^2 * x[j]
        end
        s
    end
end
@kernel size_by_input(q::V) = begin
    mu = q[2] .+ zeros(round(Int, q[1]))
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]
        end
        s
    end
end
# Here the number under the dot is the size: `zeros.(3)` has three entries.
@kernel size_under_a_dot(q::V) = begin
    mu = zeros.(round(Int, q[1]))
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += q[2] + mu[i]
        end
        s
    end
end
@kernel beside_a_ref(q::V, x::V) = begin
    mu = x .* Ref(2.0) .+ q[1]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2 * q[2]
        end
        s
    end
end
@kernel beside_a_tuple(q::V, x::V) = begin
    mu = x .* (1.0, 2.0, 3.0) .* q[1]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2 + q[2]
        end
        s
    end
end
# What `similar` and `zero` give has the size of their argument, and nothing of its values.
@kernel fills_similar(q::V, x::V) = begin
    lp::Float64 = begin
        w, s = similar(q), 0.0
        for t in eachindex(x)
            for j in eachindex(w)
                w[j] = q[j] * x[t]
            end
            s += sin(sum(w))
        end
        s
    end
end
@kernel fills_zero(q::V, x::V) = begin
    lp::Float64 = begin
        w = zero(q)
        for j in eachindex(w)
            w[j] = q[j]^2 * x[1]
        end
        sum(w)
    end
end
@kernel fills_a_matrix(q::V, X::Matrix{Float64}) = begin
    lp::Float64 = begin
        W = similar(X)
        for j in 1:size(X, 2), i in 1:size(X, 1)
            W[i, j] = q[1] * X[i, j]^2 + q[2]
        end
        sum(W)
    end
end
# Two calls of the same text are two arrays.
@kernel two_similar(q::V, x::V) = begin
    lp::Float64 = begin
        a, c = similar(q), similar(q)
        for j in eachindex(q)
            a[j] = q[j] * x[1]
            c[j] = q[j]^2
        end
        sum(a .* c)
    end
end
@kernel fills_sized(q::V, x::V) = begin
    lp::Float64 = begin
        w, s = similar(q, length(x)), 0.0
        for i in eachindex(w)
            w[i] = q[1] * x[i]^2 + q[2]
        end
        for i in eachindex(w)
            s += sin(w[i]) * w[1]
        end
        s
    end
end
@kernel fills_sized_matrix(q::V, x::V) = begin
    lp::Float64 = begin
        W = similar(q, Float64, 2, length(x))
        for j in 1:size(W, 2), i in 1:size(W, 1)
            W[i, j] = q[i] * x[j]
        end
        sum(abs2, W)
    end
end
# The way back asks a matrix that the pass writes into for its axes again.
@kernel fills_by_axes(q::V, x::V) = begin
    lp::Float64 = begin
        W = zeros(2, length(x))
        for j in axes(W, 2), i in axes(W, 1)
            W[i, j] = q[i] * x[j]^2
        end
        sum(abs2, W)
    end
end
# These stay as they are written.
@kernel sized_as_another(q::V, x::V) = begin
    lp::Float64 = begin
        w, s = similar(q, size(x)), 0.0
        for i in eachindex(w)
            w[i] = q[1] * x[i]
        end
        for i in eachindex(w)
            s += w[i]^2
        end
        s
    end
end
@kernel zero_of_complex(q::V, z::Vector{ComplexF32}) = begin
    lp::Float64 = begin
        w, s = zero(z), 0.0
        for i in eachindex(w)
            s += q[1] * (real(w[i]) + i)
        end
        s
    end
end
@kernel similar_of_complex(q::V, z::Vector{ComplexF32}) = begin
    lp::Float64 = begin
        w, s = similar(z), 0.0
        for i in eachindex(w)
            w[i] = z[i]
        end
        for i in eachindex(w)
            s += q[1] * real(w[i])
        end
        s
    end
end
@kernel similar_by_input(q::V) = begin
    w = similar(q, round(Int, q[1]))
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(w)
            s += q[2] * i
        end
        s
    end
end
# A part of an array has the size of its index.
@kernel beside_a_view(q::V, x::V) = begin
    mu = q[1] .+ view(q, 1:length(x)) .* x
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2
        end
        s
    end
end
@kernel times_a_view(q::V, X::Matrix{Float64}) = begin
    mu = X * view(q, 1:size(X, 2)) .+ q[end]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += sin(mu[i])
        end
        s
    end
end
@kernel over_a_column(q::V, X::Matrix{Float64}) = begin
    A = X .* q[1] .+ q[2]
    mu = A[:, 1]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2
        end
        s
    end
end
@kernel over_a_vec(q::V, X::Matrix{Float64}) = begin
    mu = vec(X .* q[1]) .+ q[2]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2
        end
        s
    end
end
@kernel over_a_factor(q::V, x::V) = begin
    K = q[1]^2 .* exp.(-(x .- x') .^ 2) + 0.5 * unit
    mu = cholesky(Symmetric(K)).L * x .+ q[2]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i]^2
        end
        s
    end
end
@kernel over_a_solution(q::V, x::V) = begin
    K = q[1]^2 .* exp.(-(x .- x') .^ 2) + 0.5 * unit
    mu = cholesky(Symmetric(K)) \ (x .- q[2])
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(mu)
            s += mu[i] * x[i]
        end
        s
    end
end
@kernel view_by_input(q::V, x::V) = begin
    part = view(x, 1:round(Int, q[1]))
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(part)
            s += part[i] * q[2]
        end
        s
    end
end
@kernel mask_by_input(q::V, x::V) = begin
    part = x[x .> q[1]]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(part)
            s += part[i] * q[2]
        end
        s
    end
end
@kernel range_by_input(q::V, x::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in 0.5:q[1]
            s += t * q[2]
        end
        s
    end
end
@kernel entry_by_input(q::V, x::V) = begin
    part = [x[1:round(Int, q[1])], x][1]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(part)
            s += part[i] * q[2]
        end
        s
    end
end
@kernel entry_by_position(q::V, x::V) = begin
    part = [x[1:round(Int, q[1])], x][CartesianIndex(1)]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(part)
            s += part[i] * q[2]
        end
        s
    end
end
@kernel column_by_input(q::V, x::V) = begin
    part = zeros(round(Int, q[1]), 2)[:, 1]
    lp::Float64 = begin
        s = 0.0
        for i in eachindex(part)
            s += part[i] + q[2]
        end
        s
    end
end
# The weights of a mixture, made before the loop: `1 - w` in the loop, with a name of its own
# there or before the loop, and one that is `w` again, up to a number.
@kernel weight_before(q::V, y::V) = begin
    w = logistic(q[1])
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y); s += log(w * exp(-y[t]^2 / 2) + (1 - w) * exp(-(y[t] - q[2])^2 / 2)); end
        s
    end
end
@kernel weights_before(q::V, y::V) = begin
    w = logistic(q[1])
    v = 1 - w
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y); s += log(w * exp(-y[t]^2 / 2) + v * exp(-(y[t] - q[2])^2 / 2)); end
        s
    end
end
# One of the two slopes is the same in every pass.
@kernel level_or_data(q::V, y::V) = begin
    w = logistic(q[1])
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += w + (1 - w) * y[t]; end; s; end
end
# Both get the same slope, which has a part that is the same in every pass.
@kernel level_twice(q::V, y::V) = begin
    w = logistic(q[1])
    v = 1 - w
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); z = w + y[t] - v; s += z * y[t] - z; end; s; end
end
# The number comes from outside both loops, and from the pass before.
@kernel weights_in_loops(q::V, y::V) = begin
    w = logistic(q[1])
    lp::Float64 = begin
        s, a = 0.0, w
        for j in 1:3
            u = j - w
            r = 1 - a
            for t in 1:length(y); s += log(w * exp(-y[t]^2 / 2) + u * exp(-(y[t] - q[2])^2 / 2)) + r * y[t] + a * sin(y[t]); end
            a = a / 2 + u * q[2]
        end
        s
    end
end
@kernel signs_before(q::V, y::V) = begin
    a = q[1] * q[2]
    b = -a
    c = 3 - b
    d = c - 1
    lp::Float64 = begin
        s = 0.0
        for t in 1:length(y); s += y[t] * exp(b / 3) + sin(c * y[t]) + d / (2 + cos(y[t])) + a * abs2(y[t]); end
        s
    end
end
# The same without a read of `a`, the number that both come from.
@kernel origin_unread(q::V, y::V) = begin
    a = q[1] * q[2]
    b = -a
    c = 3 - b
    lp::Float64 = begin; s = 0.0; for t in 1:length(y); s += y[t] * exp(b / 3) + sin(c * y[t]); end; s; end
end
@kernel axis_by_input(q::V, x::V) = begin
    A = q[2] .* x
    lp::Float64 = begin
        s = 0.0
        for i in 1:size(A, round(Int, q[1]))
            s += q[2]
        end
        s
    end
end
end

const LK = LoopKernels
series(n, a = 0.7) = [sin(a * i) + cos(1.7i) / 2 for i in 1:n]
const LENGTHS = (1, 2, 3, 20)
# Each kernel with what the gradient is taken in, and its inputs for `n` passes or so.
const LOOPS = [
    (LK.weight_before, :q, n -> ([0.3, -0.4], series(n))),
    (LK.weight_before, :y, n -> ([0.3, -0.4], series(n))),
    (LK.weights_before, :q, n -> ([0.3, -0.4], series(n))),
    (LK.level_or_data, :q, n -> ([0.3, -0.4], series(n))),
    (LK.level_twice, :q, n -> ([0.3, -0.4], series(n))),
    (LK.weights_in_loops, :q, n -> ([0.3, -0.4], series(n))),
    (LK.weights_in_loops, :y, n -> ([0.3, -0.4], series(n))),
    (LK.signs_before, :q, n -> ([0.3, -0.4], series(n))),
    (LK.signs_before, :y, n -> ([0.3, -0.4], series(n))),
    (LK.origin_unread, :q, n -> ([0.3, -0.4], series(n))),
    (LK.observed_ar1, :q, n -> ([0.3, 0.4, -0.2], series(n))),
    # An entry is read in every pass and written over in some, also more than once.
    (LK.written_around_the_sum, :q, n -> (series(n), [mod1(k^2, 3) for k in 1:n])),
    (LK.carried_array, :q, n -> ([0.3 + n, -0.4],)),
    (LK.observed_walk, :q, n -> ([0.3], series(n))),
    (LK.observed_walk, :y, n -> ([0.3], series(n))),
    (LK.log_of_sum, :q, n -> ([0.3, -0.4], series(n))),
    (LK.log_inside, :q, n -> ([0.3, -0.4], series(n))),
    (LK.two_sums, :q, n -> ([0.3, -0.4], series(n))),
    (LK.two_sums, :y, n -> ([0.3, -0.4], series(n))),
    (LK.grouped, :q, n -> ([0.3, -0.4, 0.9], [mod1(2i, 3) for i in 1:n], series(n))),
    (LK.latent_ar1, :q, n -> ([0.3, 0.4, -0.2], series(n), series(n, 0.3))),
    (LK.latent_ar1, :z, n -> ([0.3, 0.4, -0.2], series(n), series(n, 0.3))),
    (LK.latent_walk, :z, n -> (series(n), series(n, 0.3))),
    (LK.smoothing, :q, n -> ([0.3, 0.4], series(n))),
    (LK.smoothing, :y, n -> ([0.3, 0.4], series(n))),
    (LK.volatility, :q, n -> ([-0.3, -0.4, 0.1], series(n))),
    (LK.over_a_copy, :a, n -> (0.6, series(n))),
    (LK.over_a_copy, :y, n -> (0.6, series(n))),
    (LK.adds_the_last, :a, n -> (0.6, series(n) ./ 2)),
    (LK.adds_the_last, :y, n -> (0.6, series(n) ./ 2)),
    (LK.repeated_writes, :q, n -> (series(n) ./ 3, [mod1(2i, 3) for i in 1:n])),
    (LK.downwards, :q, n -> ([0.3, 0.4], series(n) ./ 3)),
    (LK.downwards, :y, n -> ([0.3, 0.4], series(n) ./ 3)),
    (LK.every_second, :q, n -> ([0.3, 0.4], series(n))),
    (LK.in_pairs, :q, n -> (series(n) ./ 2, series(n, 0.3) ./ 2)),
    (LK.loop_in_loop, :q, n -> ([0.3, -0.4, 0.2], series(n))),
    (LK.loop_in_loop, :y, n -> ([0.3, -0.4, 0.2], series(n))),
    (LK.branch_before, :y, n -> ([0.3, 0.4], series(n), true)),
    (LK.branch_before, :y, n -> ([0.3, 0.4], series(n), false)),
    (LK.branch_before, :q, n -> ([0.3, 0.4], series(n), false)),
    (LK.reads_several, :q, n -> (series(n) ./ 2, [mod1(3i, 4) for i in 1:n])),
    (LK.equal_arrays, :q, n -> ([0.3, 0.4], series(n))),
    (LK.equal_arrays, :y, n -> ([0.3, 0.4], series(n))),
    (LK.read_after_write, :q, n -> ([0.3, 0.4], series(n))),
    (LK.several_entries, :q, n -> (series(5), series(n, 0.3), [mod1(i, 3) for i in 1:n], [mod1(i, 3) + i % 3 for i in 1:n])),
    (LK.written_after_the_sum, :q, n -> ([0.3, 0.4], series(n))),
    (LK.offsets, :q, n -> ([0.3], series(n + 2), 3)),
    (LK.offsets, :y, n -> ([0.3], series(n + 2), 3)),
    (LK.two_results, :q, n -> ([0.3, -0.4, 0.9], series(n), [mod1(2i, 3) for i in 1:n])),
    (LK.difference_of_two, :q, n -> ([0.3, -0.4], series(n))),
    (LK.inner_runs_again, :q, n -> ([0.3, -0.4], series(n))),
    (LK.inner_runs_again, :y, n -> ([0.3, -0.4], series(n))),
    (LK.branch_in_loop, :q, n -> ([0.3, 0.4], series(n))),
    (LK.branch_in_loop, :y, n -> ([0.3, 0.4], series(n))),
    (LK.assigned_in_branch, :q, n -> ([0.3], series(n))),
    (LK.assigned_in_branch, :y, n -> ([0.3], series(n))),
    (LK.sum_in_arms, :q, n -> ([0.3, 0.4], series(n))),
    (LK.sum_in_arms, :y, n -> ([0.3, 0.4], series(n))),
    (LK.sum_in_loops, :q, n -> ([0.3, 0.4], series(n))),
    (LK.sum_in_loops, :y, n -> ([0.3, 0.4], series(n))),
    (LK.sum_read_in_arms, :q, n -> ([0.3, 0.4], series(n))),
    (LK.sum_read_in_arms, :y, n -> ([0.3, 0.4], series(n))),
    (LK.index_again, :q, n -> ([0.3, 0.4], series(n))),
    (LK.index_again, :y, n -> ([0.3, 0.4], series(n))),
    (LK.condition_again, :q, n -> ([0.3, 0.4], series(n))),
    (LK.condition_again, :y, n -> ([0.3, 0.4], series(n))),
    (LK.condition_shares, :q, n -> ([0.3, 0.4], series(n))),
    (LK.condition_shares, :y, n -> ([0.3, 0.4], series(n))),
    (LK.written_twice, :q, n -> ([0.3, 0.4], series(n))),
    (LK.written_twice, :y, n -> ([0.3, 0.4], series(n))),
    (LK.around_the_mean, :q, n -> ([0.3, 0.4], series(n))),
    (LK.around_the_mean, :y, n -> ([0.3, 0.4], series(n))),
    (LK.branch_before_write, :q, n -> ([0.3, 0.4], series(n))),
    (LK.branch_before_write, :y, n -> ([0.3, 0.4], series(n))),
    (LK.write_before_branches, :q, n -> ([0.3, 0.4], series(n))),
    (LK.write_before_branches, :y, n -> ([0.3, 0.4], series(n))),
    (LK.carried_result, :q, n -> ([0.3, 0.4], series(n))),
    (LK.carried_result, :y, n -> ([0.3, 0.4], series(n))),
    (LK.slope_in_factors, :q, n -> ([0.3, 0.4], series(n))),
    (LK.slope_in_factors, :y, n -> ([0.3, 0.4], series(n))),
    (LK.checks_in_loop, :q, n -> ([0.3, 0.4], series(n))),
    (LK.checks_in_loop, :y, n -> ([0.3, 0.4], series(n))),
    (LK.checks_inbounds, :q, n -> ([0.3, 0.4], series(n))),
    (LK.rules_in_loop, :q, n -> ([0.3, 0.4], series(n))),
    (LK.rules_in_loop, :y, n -> ([0.3, 0.4], series(n))),
    (LK.rule_of_the_same, :q, n -> ([0.3, 0.4], series(n))),
    (LK.rules_of_the_same, :q, n -> ([0.3, 0.4], series(n))),
    (LK.branch_reads_earlier, :q, n -> ([0.3, 0.4], series(n))),
    (LK.scan_ar1, :q, n -> ([0.3, 0.4, -0.2], series(n), [0.5, -0.2], [mod1(i, 2) for i in 1:n])),
    (LK.scan_ar1, :z, n -> ([0.3, 0.4, -0.2], series(n), [0.5, -0.2], [mod1(i, 2) for i in 1:n])),
    (LK.scan_ar1, :mu, n -> ([0.3, 0.4, -0.2], series(n), [0.5, -0.2], [mod1(i, 2) for i in 1:n])),
    (LK.scan_gather, :sd, n -> ([0.5, 1.2], series(n), [mod1(i, 2) for i in 1:n])),
    (LK.scan_gather, :z, n -> ([0.5, 1.2], series(n), [mod1(i, 2) for i in 1:n])),
    (LK.scan_from_whole, :theta, n -> ([0.5, 1.2], series(n))),
    (LK.scan_walk, :q, n -> ([0.3, 0.4], series(n))),
    (LK.scan_walk, :z, n -> ([0.3, 0.4], series(n))),
    (LK.scan_two, :q, n -> ([0.3, 0.4], series(n) ./ 2, series(n, 0.3) ./ 2)),
    (LK.scan_two, :y, n -> ([0.3, 0.4], series(n) ./ 2, series(n, 0.3) ./ 2)),
    ((kernel, active, n -> (cos.((1:n) .+ 0.3 .* (1:n)'), series(n), series(n, 0.4))) for active in (:A, :m, :y), kernel in
        (LK.sum_over_pairs, LK.three, LK.three_scaled, LK.feeds_two, LK.feeds_state,
            LK.scaled_later, LK.squared_later, LK.in_a_third, LK.state_in_a_third))...,
    ((kernel, active, n -> (series(3), series(n, 0.4))) for active in (:q, :y), kernel in
        (LK.times_first, LK.squared_total, LK.exponential_total, LK.weighted_inner, LK.three_deep,
            LK.factor_before, LK.factor_after, LK.reads_two_levels, LK.of_a_copy, LK.one_sum,
            LK.one_sum_then_function, LK.active_factor, LK.function_in_each_pass,
            LK.numbers_only))...,
    ((LK.starts_at_name, active, n -> (series(3) ./ 4, series(n + 2, 0.4) ./ 4)) for active in (:q, :y))...,
    ((kernel, active, n -> ([0.3, 1.2], series(n))) for active in (:q, :x), kernel in (LK.over_a_dotted_array, LK.up_to_its_length, LK.up_to_its_columns))...,
    ((kernel, active, n -> (series(3, 0.4), series(n))) for active in (:q, :x), kernel in (LK.fills_similar, LK.fills_zero, LK.two_similar, LK.fills_sized, LK.fills_sized_matrix, LK.fills_by_axes))...,
    (LK.fills_a_matrix, :q, n -> ([0.3, 1.2], [series(n) cos.(series(n))])),
    (LK.fills_a_matrix, :X, n -> ([0.3, 1.2], [series(n) cos.(series(n))])),
    (LK.beside_a_view, :q, n -> (series(n + 1, 0.4), series(n))),
    (LK.times_a_view, :q, n -> (series(3, 0.4), [series(n) cos.(series(n))])),
    (LK.over_a_column, :q, n -> ([0.3, 1.2], [series(n) cos.(series(n))])),
    (LK.over_a_vec, :q, n -> ([0.3, 1.2], [series(n) cos.(series(n))])),
    (LK.over_a_factor, :q, n -> ([0.3, 1.2], series(n))),
    (LK.over_a_solution, :q, n -> ([0.3, 1.2], series(n))),
    (LK.beside_a_ref, :q, n -> ([0.3, 1.2], series(n))),
    (LK.beside_a_tuple, :q, n -> ([0.3, 1.2], series(3, n / 7))),
]
moved_by(x::Number, i, h) = x + h
moved_by(x::Array, i, h) = (x = copy(x); x[i] += h; x)
central(f, args, k; h = 1e-5) = map(args[k] isa Number ? 1 : LinearIndices(args[k])) do i
    at(h) = f((j == k ? moved_by(a, i, h) : a for (j, a) in enumerate(args))...)
    (at(h) - at(-h)) / 2h
end
near(a, b, tolerance) = all(abs.(a .- b) .<= tolerance .* (1 .+ abs.(b)))
bytes_of(f, args) = kept_bytes(f, args...)

# `Ref(2.0)` is a new object on every call, in the density too.
const NOT_REUSED = (LK.beside_a_ref,)
# Before its repair the core makes every array anew where a branch gives several names and
# one arm always throws, also in a kernel written that way by hand.
const BY_THE_CORE = (LK.checks_in_loop,)
@testset "loops: $(kernel.want_names[1]) of $k, in $active" for (k, (kernel, active, inputs)) in enumerate(LOOPS)
    ours = prepare(gradient_kernel(kernel; active, want = :lp))
    density = prepare(extract(kernel; want = :lp))
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)
    at = findfirst(==(active), kernel.have_names)
    for n in LENGTHS
        args = inputs(n)
        value, slope = ours(args...)
        theirs = ask_enzyme(enzyme, args...)
        @test near(value, density(args...), 1e-13)
        theirs === nothing || @test near(value, first(theirs), 1e-13)
        true_ones = central(density, args, at)
        @test near(slope, true_ones, 1e-6)
        # `[x;]` is an array for a number too.
        theirs === nothing || like_enzyme(([slope;],), ([last(theirs);],), ([true_ones;],); known = 1e-6)
        @test typeof(slope) == typeof(args[at])
        reused = prepare_nonallocating(gradient_kernel(kernel; active, want = :lp), args...)
        # The core takes `log(exp(x))` as `x` in one of the two programs only.
        again, slopes = reused(args...)
        @test near(again, value, 1e-13) && near(slopes, slope, 1e-12)
        kernel in BY_THE_CORE || @test bytes_of(reused, args) == 0 broken = kernel in NOT_REUSED
    end
end

@testset "loops: an array under a second name" begin
    value, slope = prepare(gradient_kernel(LK.same_matrix; active = :q, want = :lp))([0.3, 0.4])
    @test value ≈ 1.3 && slope == [3.0, 1.0]
    # The copy keeps 2q, whatever is written into `w`.
    value, slope = prepare(gradient_kernel(LK.copied_vector; active = :q, want = :lp))([0.3, 0.4], [2.0, 1.5])
    @test value ≈ 1.0 && slope ≈ [2.4, 3.2]
end

@testset "loops: no pass, and what is not a number" begin
    f(kernel, active) = prepare(gradient_kernel(kernel; active, want = :lp))
    none = Float64[]
    @test f(LK.log_inside, :q)([0.3, 0.4], none) == (0.1, [0.0, 0.0])
    @test f(LK.two_sums, :y)([0.3, 0.4], none) == (0.5, none)
    @test f(LK.latent_walk, :z)(none, none) == (0.0, none)
    @test f(LK.smoothing, :q)([0.3, 0.4], none) == (0.0, [0.0, 0.0])
    @test f(LK.every_second, :q)([0.3, 0.4], none) == (0.3, [1.0, 0.0])
    @test f(LK.rules_of_the_same, :q)([0.3, 0.4], none) == (0.0, [0.0, 0.0])
    # The other loop of this one has three passes.
    @test all(isapprox.(f(LK.rule_of_the_same, :q)([0.3, 0.4], none), (6 * log(0.4), [0.0, 6 / 0.4])))
    @test f(LK.squared_later, :A)(zeros(0, 0), none, none) == (0.0, zeros(0, 0))
    @test f(LK.over_a_column, :q)([0.3, 0.4], zeros(0, 2)) == (0.0, [0.0, 0.0])
    @test f(LK.over_a_factor, :q)([0.3, 0.4], none) == (0.0, [0.0, 0.0])
    @test f(LK.times_first, :q)([0.3, 0.4, 0.5], none) == (0.0, zeros(3))
    @test f(LK.carried_result, :q)([0.3, 0.4], none) == (0.3, [1.0, 0.0])
    # An infinite factor of a sum over no passes.
    @test f(LK.observed_ar1, :q)([0.3, 0.4, -800.0], [1.0]) == (0.0, zeros(3))
    y = series(5)
    y[3] = NaN
    value, slope = f(LK.observed_ar1, :q)([0.3, 0.4, 0.1], y)
    @test isnan(value) && all(isnan, slope)
    value, slope = f(LK.latent_walk, :z)(series(5), y)
    @test isnan(value) && all(isnan, slope[1:3]) && !any(isnan, slope[4:5])
end

@testset "loops: whole numbers do not wrap around, and Float32 stays" begin
    of(kernel, args...) = prepare(gradient_kernel(kernel; active = :theta,
        types = NamedTuple{Tuple(kernel.have_names[2:end])}(map(typeof, args))))(0.5, args...)
    @test of(LK.counted, fill(Int32(2)^30, 4)) == (2.0^31, 2.0^32)
    @test of(LK.counted, fill(0xff, 2)) == (255.0, 510.0)
    @test of(LK.counted_twice, fill(Int32(50_000), 2), fill(Int32(50_000), 2)) == (2.5e9, 5e9)
    @test of(LK.counted_twice, fill(0xff, 2), fill(0xff, 2)) == (65025.0, 130050.0)
    q, y = Float32[0.3, 0.4], Float32.(series(20))
    value, slope = prepare(gradient_kernel(LK.single; active = :q))(q, y)
    reference, slopes = ad_value_and_gradient_kernel(LK.single, AutoEnzyme(); active = :q, want = :lp)(q, y)
    @test (value, slope) isa Tuple{Float32,Vector{Float32}}
    in_64(q) = (x = s = 0.0; for yt in y; x = tanh(q[1]) * x + q[2] * yt; s -= (yt - x)^2 / 2; end; s)
    @test near(value, in_64(Float64.(q)), 1.0f-5)
    @test near(value, reference, 1.0f-5)
    true_ones = central(in_64, (Float64.(q),), 1)
    @test near(slope, true_ones, 1.0f-5)
    like_enzyme((slope,), (slopes,), (true_ones,); tolerance = 1.0f-5)
end

# Each slope against itself: beside the usual limit 0 passes for 3e-30.
by_itself(slopes) = max.(1e-40, abs.(slopes))
# `z / sigma` is added up as `z`, which can be too small or too large for the 32 bits of
# `mu` where the slope is not.
@testset "loops: a parameter of 32 bits and data of 64" begin
    g = gradient_kernel(LK.two_sizes; active = :q, want = :lp)
    of_numbers = prepare(gradient_kernel(LK.two_sizes_of_numbers; active = (:mu, :sigma), want = :lp))
    enzyme = ad_value_and_gradient_kernel(LK.two_sizes, AutoEnzyme(); active = :q, want = :lp)
    density(mu, sigma, y) = -sum(abs2, (big.(y) .- mu) ./ big(sigma)) / 2
    for (q, y) in ((Float32[0, 1f-30], fill(1e-80, 3)), (Float32[0, 1f30], fill(1e80, 3)), (Float32[0.3, 0.8], [1.0, 2.0, -0.5]))
        # The density is a square in `mu`, so that a central difference has no error of its own.
        h = big(sum(abs, y))
        exact = Float32[(density(q[1] + h, q[2], y) - density(q[1] - h, q[2], y)) / 2h,
            sum(abs2, big.(y) .- q[1]) / big(q[2])^3]
        reference = last(enzyme(q, y))
        for run in (prepare(g), prepare_nonallocating(g, q, y))
            slopes = last(run(q, y))
            @test slopes isa Vector{Float32}
            like_enzyme((slopes,), (reference,), (exact,); tolerance = 1.0f-5, size_of = by_itself)
        end
        slopes = of_numbers(q[1], q[2], y)[2:3]
        @test slopes isa NTuple{2,Float32}
        like_enzyme(([slopes...],), (reference,), (exact,); tolerance = 1.0f-5, size_of = by_itself)
    end
    @test prepare(g)(Float32[0.3, 0.8], Float64[]) == (0.0, Float32[0, 0])
    # Numbers in the source and what stands before the loop's result keep their 64 bits too.
    for (kernel, slope, data...) in ((LK.small_factor, 3f-10, fill(1e50, 3)), (LK.small_divisor, 3f10, fill(1e-50, 3)),
            (LK.small_total, 3f-10, fill(1e50, 3)), (LK.two_shares, 3f-10, fill(3e50, 3), fill(2e50, 3)), (LK.small_addend, 3f-30, zeros(3), 1f-30))
        g = gradient_kernel(kernel; active = :q, want = :lp)
        reference = last(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(Float32[2], data...))
        # In `small_addend` Enzyme takes the slope of `q[1] / sigma`, a number of 32 bits, in 32 bits, and gives 0.
        for run in (prepare(g), prepare_nonallocating(g, Float32[2], data...))
            slopes = last(run(Float32[2], data...))
            @test slopes isa Vector{Float32}
            like_enzyme((slopes,), (reference,), ([slope],); tolerance = 1.0f-5, size_of = by_itself)
        end
    end
end

@testset "scans: no step, one length, and whole numbers" begin
    f(kernel, active; types...) = prepare(gradient_kernel(kernel; active, want = :lp, types = (; types...)))
    none = Float64[]
    @test f(LK.scan_two, :q)([0.3, 0.4], none, none) == (0.0, [0.0, 0.0])
    @test f(LK.scan_two, :y)([0.3, 0.4], none, none) == (0.0, none)
    # The initial value is the only entry.
    @test f(LK.scan_walk, :q)([0.3, 0.4], [0.5])[2] ≈ [0.2 + cos(0.3), 0.0]
    # A read that no step makes does not fail.
    @test f(LK.scan_ar1, :q)([0.3, 0.4, 0.1], none, none, [7]) == (0.0, zeros(3))
    @test_throws DimensionMismatch f(LK.scan_two, :q)([0.3, 0.4], [1.0, 2.0], [1.0, 2.0, 3.0])
    @test f(LK.scan_of_sums, :theta; y = Vector{Int32})(0.5, fill(Int32(2)^30, 5)) == (5 * 2.0^30, 10 * 2.0^30)
end

@testset "loops: the steps are written once, and sums need one loop" begin
    source(kernel, active) = string([r.source for r in gradient_kernel(kernel; active, want = :lp).graph.recipes])
    loops(kernel, active) = length(collect(eachmatch(r"for ", source(kernel, active))))
    @test loops(LK.observed_ar1, :q) == 1
    @test loops(LK.observed_walk, :y) == 1
    @test loops(LK.smoothing, :q) == 2
    # `-z^2 / 2` is in the density: the slope in `sigma` adds up `z^2` and divides once behind
    # the loop. Where the density has no such product, `z / sigma` stays in the loop.
    in_loop(kernel) = count(" / ", match(r"for .*?\n    end"s, source(kernel, :q)).match)
    @test in_loop(LK.half_squares) == 2 && in_loop(LK.square_in_a_branch) == 2 && in_loop(LK.weighted_ratio) == 2
    # The value's own sum serves for the slope, unless it starts elsewhere or holds more.
    sums(kernel) = count(r"_sum\w* = 0", source(kernel, :q))
    @test sums(LK.half_squares) == 0 && sums(LK.square_after_start) == 1 && sums(LK.square_and_log) == 1
    # An array written once for each entry is its own record.
    @test !occursin("_kept", source(LK.latent_ar1, :q))
    # A sum goes on through the arms of a branch, whose condition is asked once in a
    # pass, and through a loop inside.
    for active in (:q, :y)
        @test loops(LK.sum_in_arms, active) == 1
        @test length(collect(eachmatch(r"\bif ", source(LK.sum_in_arms, active)))) == 1
        @test loops(LK.sum_in_loops, active) == 2
    end
    @test loops(LK.sum_read_in_arms, :q) == 2
    # No index and no `Bool` is kept, only the numbers that they come from.
    @test !occursin(r"zeros\((Core\.)?(Int|Bool)", source(LK.index_again, :q) * source(LK.condition_again, :q))
    # `log1p(exp(x))` and its slope share the exponential.
    @test length(collect(eachmatch(r"\b(_native_)?exp\(", source(LK.sum_in_arms, :q)))) == 1
    # What `phi * c` and `c` add up to in all passes takes one sum.
    @test !occursin(r"_sum \+ \(", source(LK.around_the_mean, :q))
    # The entries of a scan are written once each, so what they hand back is read where it is.
    @test !occursin("copy(", source(LK.scan_ar1, :z))
    # On the way back a product goes into the sum that reads it, the value stays as written.
    @test occursin("muladd(", source(LK.slope_in_factors, :q))
    # A slope that each pass multiplies last is carried as its two factors.
    for kernel in (LK.around_the_mean, LK.carried_result)
        @test occursin("_left", source(kernel, :q)) && occursin("_right", source(kernel, :q))
    end
    # Each way back goes behind its own branch, so each of the two runs once. The other four
    # read an entry of `q` before the loop and add to one after it, if there is a pass.
    @test length(collect(eachmatch(r"\bif ", source(LK.branch_before_write, :q)))) == 2 + 4
    density, slope = split(source(LK.slope_in_factors, :q), "for back"; limit = 2)
    @test !occursin("muladd", density) && occursin("muladd", slope)
end

@testset "loops: in JavaScript" begin
    if ReactiveKernelsJS.default_node() !== nothing
        for (kernel, q) in ((LK.observed_ar1, [0.3, 0.4, -0.2]), (LK.sum_in_arms, [0.3, 0.4]), (LK.index_again, [0.3, 0.4]),
                (LK.condition_again, [0.3, 0.4]), (LK.slope_in_factors, [0.3, 0.4]), (LK.around_the_mean, [0.3, 0.4])), n in (0, 7)
            g = gradient_kernel(kernel; active = :q, want = :lp)
            value, slope = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, series(n))])).value
            reference, slopes = prepare(g)(q, series(n))
            @test near(value, reference, 1e-13) && near(slope, slopes, 1e-12)
        end
    end
end

# The number of passes `n` of the second statement comes out of the first, which adds up `q` too.
module HandedOn
using ReactiveKernels
const V = Vector{Float64}
for (name, made) in ((:from_entry, :(n = round(Int, q[1]))), (:by_branch, :(n = q[1] > 0 ? 3 : 5)),
        (:by_passes, :(n = 0; for i in eachindex(q); n += q[i] > 0 ? 1 : 0; end)),
        (:by_stored_entry, :(ns = zeros(Int, 2); for i in 1:2; ns[i] = round(Int, q[i]); end; n = ns[1])),
        (:by_data, :(n = 0; for i in eachindex(y); n += y[i] > 0 ? 1 : 0; end)))
    @eval @kernel $name(q::V, y::V) = begin
        (n, s) = begin; t = 0.0; for i in eachindex(q); t += q[i]; end; $made; (n, t); end
        lp::Float64 = begin; u = s; for i in 1:n; u += q[2]; end; u; end
    end
end
@kernel by_stored_array(q::V, y::V) = begin
    (ns, s) = begin; t = 0.0; a = zeros(Int, 2); for i in 1:2; t += q[i]; a[i] = round(Int, q[i]); end; (a, t); end
    lp::Float64 = begin; u = s; for i in 1:ns[1]; u += q[2]; end; u; end
end
end
# A multiplier written inside the loop reaches only what the passes read. The documentation of `gradient_kernel` says so.
@kernel multiplied_inside(q::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}, c::Float64) = begin
    lp::Float64 = begin; s = 0.0; for i in eachindex(y); s += c * q[g[i]] * y[i]; end; s; end
end
@testset "loops: a multiplier inside the loop leaves the entries alone that no pass reads" begin
    slope = prepare(gradient_kernel(multiplied_inside; active = :q, want = :lp); want = :q_bar)
    for (c, expected) in ((2.0, [2.0, 0.0, 4.0]), (Inf, [Inf, 0.0, Inf]), (NaN, [NaN, 0.0, NaN]))
        @test isequal(slope([1.0, 2.0, 3.0], [1.0, 2.0], [1, 3], c), expected)
    end
end

@testset "loops: what is refused, and why" begin
    message(kernel, active = :q) = try
        gradient_kernel(kernel; active)
        "nothing"
    catch e
        e isa GradientError ? sprint(showerror, e) : rethrow()
    end
    @test occursin("while", message(LK.while_loop))
    @test occursin("break", message(LK.stops_early))
    @test occursin("number of passes depends", message(LK.counted_by_input))
    @test occursin("number of passes depends", message(LK.chosen_by_input))
    @test occursin("number of passes depends", message(LK.counts_entries))
    @test occursin("number of passes depends", message(LK.size_by_input))
    @test occursin("number of passes depends", message(LK.axis_by_input))
    @test occursin("number of passes depends", message(LK.size_under_a_dot))
    # A count that one statement hands to another is followed to what it was made from, and a sum beside it is not.
    for name in (:from_entry, :by_branch, :by_passes, :by_stored_entry, :by_stored_array)
        @test occursin("number of passes depends", message(getglobal(HandedOn, name)))
    end
    @test message(HandedOn.by_data) == "nothing"
    for kernel in (LK.view_by_input, LK.mask_by_input, LK.column_by_input, LK.range_by_input, LK.entry_by_input, LK.entry_by_position, LK.similar_by_input)
        @test occursin("number of passes depends", message(kernel))
    end
    for kernel in (LK.skips, LK.write_in_branch, LK.loop_in_branch)
        @test message(kernel) != "nothing"
    end
    @testset "what a write has changed" for (kernel, active) in ((LK.branch_reads_changed, :q),
            (LK.branch_reads_changed, :y), (LK.branch_without_loop, :q), (LK.inner_reads_changed, :q),
            (LK.whole_reads_changed, :q), (LK.product_reads_changed, :q))
        @test occursin("written over", message(kernel, active))
    end
    @test occursin("another value may share", message(LK.shares_memory))
    @test occursin("another value may share", message(LK.shares_after_branch))
    @test occursin("another value may share", message(LK.shares_in_loop))
end

@testset "loops: several arrays from one loop" begin
    D = parentmodule(gradient_kernel)
    # On the way back too, where a call that is there already is not written again.
    for forward in (true, false)
        b = D.Builder(LoopKernels)
        b.forward = forward
        push!(b.used, :y)
        b.types[:y] = Vector{Float64}
        n = D.write!(b, length, :y)
        both = D.filled!(b, [:root, :twice], (Float64, Float64), n) do body, k
            x = D.write!(body, getindex, :y, k)
            Any[D.write!(body, sqrt, x), D.write!(body, *, x, 2)]
        end
        steps, atoms = D.written(b, D.Block(b.steps, both.atoms))
        f = Base.eval(LoopKernels, Expr(:->, :y, Expr(:block, steps..., Expr(:tuple, atoms...))))
        @test Base.invokelatest(f, [4.0, 9.0]) == ([2.0, 3.0], [8.0, 18.0])
        @test Base.invokelatest(f, Float64[]) == (Float64[], Float64[])
        @test count(s -> occursin("for ", string(s)), steps) == 1
    end
end

@testset "loops: a check in a pass" begin
    for active in (:q, :y), want in ((:lp, Symbol(active, :_bar)), Symbol(active, :_bar), :lp)
        slope = prepare(gradient_kernel(LK.checks_in_loop; active); want)
        slope([0.3, 0.4], [1.0, -1.0])
        slope([0.3, 0.4], Float64[])
        @test_throws DomainError slope([0.3, 0.4], [1.0, 6.0, -1.0])
        @test_throws ErrorException slope([0.3, 0.4], [1.0, 4.0, -1.0])
        @test_throws ErrorException slope([0.3, 0.4], [-5.0, -1.0])
    end
    for want in ((:lp, :q_bar), :q_bar, :lp)
        slope = prepare(gradient_kernel(LK.checks_inbounds; active = :q); want)
        @test_throws DomainError slope([0.3, 0.4], [1.0, 6.0])
        @test_throws ArgumentError slope([0.3, 0.4], [1.0, -6.0])
    end
end

# `similar(q, size(x))`, and a type of entry whose name alone is another type.
@testset "loops: an array made like another that is not written as zeros" begin
    q, x, z = [0.5, -1.0], [1.0, 2.0, -0.5], ComplexF32[1 + 2im, 3, -0.5im]
    slope(kernel, data) = prepare(gradient_kernel(kernel; active = :q, want = :lp))(q, data)
    @test all(slope(LK.sized_as_another, x) .≈ (0.25 * sum(abs2, x), [sum(abs2, x), 0]))
    @test all(slope(LK.zero_of_complex, z) .≈ (3.0, [6, 0]))
    @test all(slope(LK.similar_of_complex, z) .≈ (2.0, [4, 0]))
end

# The slope of the weight is a sum of small differences. Taken as the difference of a sum for
# `w` and one for `1 - w`, it would be up to 2e-10 off here.
@testset "loops: the weights of two parts that are nearly alike" begin
    y = series(1000)
    for kernel in (LK.weight_before, LK.weights_before)
        g = prepare(gradient_kernel(kernel; active = :q, want = :lp))
        for x in -2:0.25:2, mean in (0.01, -0.4)
            w = 1 / (1 + exp(-big(x)))
            one, two = exp.(-big.(y) .^ 2 ./ 2), exp.(-(big.(y) .- mean) .^ 2 ./ 2)
            @test first(last(g([x, mean], y))) ≈ w * (1 - w) * sum((one .- two) ./ (w .* one .+ (1 - w) .* two)) rtol = 1e-11
        end
    end
    # `n - sum(y)` would lose half of the digits.
    y, w = 1 .+ y ./ 10_000, 1 / (1 + exp(-big(0.3)))
    for (kernel, times) in ((LK.level_or_data, 1), (LK.level_twice, -2))
        g = prepare(gradient_kernel(kernel; active = :q, want = :lp))
        @test first(last(g([0.3], y))) ≈ times * w * (1 - w) * sum(1 .- big.(y)) rtol = 1e-12
    end
end

# A loop forms no product that the density does not have: that can be 0 or infinite where
# the value and the slope are ordinary numbers.
@testset "loops: the same data in another unit" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    q, y = [0.3, 0.4, -0.2], [0.5, -1.0, 2.0, 0.25]
    plain = slopes(LK.observed_ar1, q, y)
    for u in (1e-170, 1e170)
        got = slopes(LK.observed_ar1, [0.3u, 0.4, -0.2 + log(u)], y .* u)
        @test got[2] ≈ plain[2] rtol = 1e-10
        @test got[3] ≈ plain[3] rtol = 1e-10
        @test got[1] ≈ plain[1] / u rtol = 1e-10
        @test only(slopes(LK.weighted_ratio, [u], fill(u, 3), fill(u, 3))) ≈ -3 rtol = 1e-14
    end
    plain = slopes(LK.observed_ar1_32, Float32.(q), Float32.(y))
    for u in (1f-23, 1f20)
        got = slopes(LK.observed_ar1_32, [0.3f0 * u, 0.4f0, -0.2f0 + log(u)], Float32.(y) .* u)
        @test all(isapprox.(got, plain ./ [u, 1, 1]; rtol = 1f-3))
        @test only(slopes(LK.weighted_ratio32, [u], fill(u, 3), fill(u, 3))) ≈ -3 rtol = 1f-6
    end
    # The square is there, and the product comes from another term, whose slope is not small.
    for u in (1.0, 1e-160, 1e-170)
        @test only(slopes(LK.square_and_product, [2.0], fill(u, 3), u)) ≈ 3u rtol = 1e-14
        @test only(slopes(LK.square_and_quotient, [2.0], fill(u, 3), u)) ≈ 3u rtol = 1e-14
    end
    @test only(slopes(LK.square_and_quotient32, [2f0], fill(1f-23, 3), 1f-23)) ≈ 3f-23 rtol = 1f-6
    @test only(slopes(LK.square_in_exp, [2.0], fill(1e170, 3), 1e170)) ≈ 3e170 rtol = 1e-14
    # `sigma` has 32 bits and the square 64: 3e-110 / 1e-90.
    @test only(slopes(LK.half_squares_two_sizes, [1f-30], fill(1e-55, 3))) ≈ 3f-20 rtol = 1f-5
    # The pass reads `z` elsewhere too, starts its sum at another number or adds more to it.
    for sigma in (0.5, 2.0)
        squares, rest = sum(abs2, y) / sigma^3, sum(y) / sigma^2
        @test only(slopes(LK.square_asked, [sigma], y)) ≈ squares
        @test only(slopes(LK.square_after_start, [sigma], y)) ≈ squares
        @test only(slopes(LK.square_and_log, [sigma], y)) ≈ squares - length(y) / sigma
        @test only(slopes(LK.square_stored, [sigma], y)) ≈ squares + rest
        @test only(slopes(LK.square_handed_on, [sigma], y)) ≈ squares - sum(y[1:end-1]) / sigma^2
    end
    @test only(slopes(LK.square_after_start, [1.0], fill(1e-3, 6))) ≈ 6e-6 rtol = 1e-14
    # Factors that are a power of two, and others that `ispow2` or a minus sign does not take.
    for (kernel, times) in ((LK.half_squares_true, 1), (LK.half_squares_unsigned, 1), (LK.halves_times, 1), (LK.half_squares_pi, π))
        @test only(slopes(kernel, [2.0], y)) ≈ times * sum(abs2, y) / 8
    end
    # The value's own sum in a loop in a loop, with a scale for each outer pass.
    Y, q = [0.5 -1.0 2.0; 0.25 0.75 -1.5], [0.3, 0.4, -0.2]
    inner = vec(sum(abs2, Y; dims = 1)) .* exp.(-2 .* q)
    @test slopes(LK.half_squares_in_columns, q, Y) ≈ inner .* q[1] .- [sum(inner) / 2, 0, 0]
    # A term `-z^2 / 2` that is too small for the numbers is 0 in the value, and its slope in
    # `sigma` is 0 with it: 3e-240 and 3f-36 by Enzyme.
    @test prepare(gradient_kernel(LK.half_squares; active = :q))([1e-100], fill(1e-270, 3)) == (0.0, [0.0])
    @test prepare(gradient_kernel(LK.half_squares32; active = :q))([1f-10], fill(1f-33, 3)) == (0f0, [0f0])
    # The squares add up to 3e308, which is too large, and their halves do not.
    value, slope = prepare(gradient_kernel(LK.half_squares; active = :q))([1e100], fill(1e254, 3))
    @test value ≈ -1.5e308 && only(slope) ≈ 3e208
    @test only(slopes(LK.square_and_log, [1e100], fill(1e254, 3))) ≈ 3e208
    # `sigma = 1e300 * q`: 1e-4 by Enzyme, and where the squares are divided in each pass.
    @test only(slopes(LK.steep_sigma, [1e-320], [1e-162 * (1e300 * 1e-320)])) == 0
    # The slope of `z^2` alone is `2z`, which is divided in each pass.
    @test only(slopes(LK.squares_only, [1e-100], fill(1e-270, 3))) ≈ -6e-240 rtol = 1e-14
    @test only(slopes(LK.squares_only32, [1f-10], fill(1f-33, 3))) ≈ -6f-36 rtol = 1f-6
    @test only(slopes(LK.half_squares, [2.0], y)) ≈ sum(abs2, y) / 8 && slopes(LK.half_squares, [2.0], Float64[]) == [0.0]
end

# The total starts as a number without a gradient, so the pass is written a second time.
# What the first attempt gave a name, a function or a type, needs one again.
@testset "loops: names given in a pass that is written twice" begin
    q, y, z = [0.5, -1.0, 0.25], [1.0, 2.0, 4.0], ComplexF32[1, 2, 3]
    slope(name) = prepare(gradient_kernel(Twice.KERNELS[name]; active = :q))(q, y, z)
    ab = 2 * sum(q .* y)
    @test all(slope(:after) .≈ (ab + 3 * y[1], 2 .* y))
    @test all(slope(:beside) .≈ (ab * 3 * y[1], 6 .* y .* y[1]))
    @test all(slope(:two_loops) .≈ (5 * sum(q .* y), 5 .* y))
    # The arrays that are written into are known after the first attempt only.
    @test all(slope(:overwritten) .≈ (2 * sum(q) * 2 * sum(y) + 3 * q[1] * y[1], fill(4 * sum(y), 3) .+ [3 * y[1], 0, 0]))
    @test all(slope(:after_scan) .≈ (sum(cumsum(2 .* q .* y)) + 3 * q[1] * y[1], [3, 2, 1] .* 2 .* y .+ [3 * y[1], 0, 0]))
    @test all(slope(:complex_type) .≈ (sum(q) * 0.1f0, fill(0.1f0, 3)))
    @test all(slope(:tuple_type) .≈ (q[1] * sum(q .* cumsum(y)), q[1] .* cumsum(y) .+ [sum(q .* cumsum(y)), 0, 0]))
end

# A statement of its own inside a pass, as the call of a helper with a loop makes one. The
# way back through the pass is written twice here, for the factor `q[1]` of the total.
@testset "loops: a statement with a loop inside a pass" begin
    D = parentmodule(gradient_kernel)
    # Arrays filled in the pass, or one number that a loop there adds up.
    function filled(pass, yi)
        both = D.filled!(pass, [:root, :twice], (Float64, Float64), D.write!(pass, length, :q)) do body, k
            x = D.write!(body, getindex, :q, k)
            Any[D.write!(body, sqrt, x), D.write!(body, *, x, 2)]
        end
        D.write!(pass, *, D.write!(pass, sum, both.atoms[2]), yi)
    end
    # The way back of the square needs the array itself.
    function squared(pass, yi)
        both = D.filled!(pass, [:root, :twice], (Float64, Float64), D.write!(pass, length, :q)) do body, k
            x = D.write!(body, getindex, :q, k)
            Any[D.write!(body, sqrt, x), D.write!(body, *, x, 2)]
        end
        D.write!(pass, *, D.write!(pass, D.dot, both.atoms[2], both.atoms[2]), yi)
    end
    added(pass, yi) = D.region_of!(pass, [:s]) do own
        only(D.loop!(own, D.write!(own, length, :q), [:s], Any[0.0]) do body, k, held
            x = D.write!(body, getindex, :q, k)
            Any[D.write!(body, +, held[1], D.write!(body, *, D.write!(body, *, x, 2), yi))]
        end)
    end
    function slope(statement, factor, q, y)
        b = D.Builder(LoopKernels)
        for x in (:q, :y)
            push!(b.used, x)
            b.types[x] = Vector{Float64}
        end
        push!(b.active, :q)
        total = D.region_of!(b, [:total]) do inner
            first_entry = D.write!(inner, getindex, :q, 1)
            sums = D.loop!(inner, D.write!(inner, length, :y), [:t], Any[0.0]) do pass, position, inside
                Any[D.write!(pass, +, inside[1], statement(pass, D.write!(pass, getindex, :y, position)))]
            end
            factor ? D.write!(inner, *, only(sums), first_entry) : only(sums)
        end
        b.forward = false
        w = D.Sweep(b)
        D.give!(w, total, 1)
        D.backwards!(w, copy(b.steps))
        steps, atoms = D.written(b, D.Block(b.steps, Any[total, D.total!(w, :q)]))
        f = Base.eval(LoopKernels, Expr(:->, Expr(:tuple, :q, :y), Expr(:block, steps..., Expr(:tuple, atoms...))))
        Base.invokelatest(f, q, y)
    end
    q, y = [4.0, 9.0], [1.0, 0.5]
    # The sum of the filled array is added up in the loop that fills it.
    for statement in (added, filled)
        @test all(slope(statement, false, q, y) .== (39.0, [3.0, 3.0]))
        @test all(slope(statement, true, q, y) .== (156.0, [51.0, 12.0]))
        @test all(slope(statement, true, q, Float64[]) .== (0.0, [0.0, 0.0]))
    end
    for factor in (false, true)
        @test_throws "from every pass" slope(squared, factor, q, y)
    end
end

# The densities of three of the kernels for any number type. In 256 bits a difference
# quotient gives their gradients with more digits than a `Float64` has.
module ExactLoops
function observed_ar1(q, y)
    mu, phi, sigma, s = q[1], tanh(q[2]), exp(q[3]), zero(q[1])
    for t in 2:length(y)
        s += -((y[t] - mu - phi * (y[t-1] - mu)) / sigma)^2 / 2 - log(sigma)
    end
    s
end
function around_the_mean(q, y)
    phi, x, s = tanh(q[2]), q[1], zero(q[1])
    for t in eachindex(y)
        x = q[1] + phi * (x - q[1]) + y[t]
        s -= (y[t] - x)^2 / 2
    end
    s
end
function volatility(q, y)
    s, sd = zero(q[1]), one(q[1])
    for t in 2:length(y)
        sd = sqrt(exp(q[1]) + 0.2 * (y[t-1] - q[3])^2 + exp(q[2]) * sd^2)
        s -= log(sd) + ((y[t] - q[3]) / sd)^2 / 2
    end
    s
end
slope(f, q, y) = setprecision(256) do
    h = big"1e-25"
    map(eachindex(q)) do i
        moved(h) = (x = big.(q); x[i] += h; f(x, big.(y)))
        (moved(h) - moved(-h)) / 2h
    end
end
end
# Products and sums are put together in another order than the density writes them, so the
# last digits can change. On an x86 processor that fuses a product with a sum, ours are at
# most 49 units off in this table and Enzyme's at most 66.
@testset "loops: how far a gradient is off, $name, $n steps" for (name, m) in ((:observed_ar1, 3), (:around_the_mean, 2), (:volatility, 3)),
        n in (3, 20, 1000)
    ours = prepare(gradient_kernel(getfield(LK, name); active = :q, want = :lp))
    y = [sin(1.3k) + 0.1 * cos(k^2) for k in 1:n]
    for q in ([0.3, 0.4, 0.1], [-0.7, 0.2, -0.3], [1.1, -0.5, 0.2])
        exact = ExactLoops.slope(getfield(ExactLoops, name), q[1:m], y)
        @test all(abs.(ours(q[1:m], y)[2] .- exact) .<= 64 .* eps.(Float64.(exact)))
    end
end
