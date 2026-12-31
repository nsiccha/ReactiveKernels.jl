# Loops that carry a vector from pass to pass, and arrays that a pass makes: against Enzyme
# and against a central difference.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
import ReactiveKernelsJAX, ReactiveKernelsWGSL
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :rk_jax_evaluate_cases) || include("../../ReactiveKernelsJAX/test/jax_python.jl")

module VectorKernels
using ReactiveKernels
using LinearAlgebra: diag, dot
using LogExpFunctions: logsumexp
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const V, M = Vector{Float64}, Matrix{Float64}

@kernel smooth(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q .* 2.0, 0.0
        for t in eachindex(y)
            x = 0.5 .* x .+ y[t]
            s -= sum(abs2, x) / 2
        end
        s
    end
end
# The loop starts from a vector and the sum of another one, both of the kernel. What the sum gets back is a number from the column of slopes that the start gets.
@kernel starts_from_a_sum(q::V, y::V) = begin
    v::V = sin.(q)
    w::V = exp.(q)
    lp::Float64 = let x = v .+ sum(w)
        for t in eachindex(y)
            x = 0.5 .* x .+ y[t]
        end
        sum(abs2, x)
    end
end
@kernel starts_from_a_sum_beside_a_vector(q::V, y::V) = begin
    v::V = sin.(q)
    w::V = exp.(q)
    lp::Float64 = let x = v .+ sum(w), half = 1.0 .- log.(w)
        for t in eachindex(y)
            x = 0.5 .* x .+ half .* y[t]
        end
        sum(abs2, x)
    end
end
@kernel starts_from_a_number(q::V, y::V) = begin
    v::V = sin.(q)
    s::Float64 = sum(abs2, q)
    lp::Float64 = let x = v .- s, z = v .* s
        for t in eachindex(y)
            x = 0.5 .* x .+ z .* y[t]
        end
        sum(abs2, x)
    end
end
# Only the last vector is read.
@kernel last_only(q::V, y::V) = begin
    lp::Float64 = begin
        x = exp.(q)
        for t in eachindex(y)
            x = x .* tanh.(x .+ y[t])
        end
        sum(x)
    end
end
@kernel by_entry(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = exp.(q), 0.0
        for t in eachindex(y)
            s += x[1] * x[end] * y[t]
            x = sin.(x) .* q
        end
        s + x[end]
    end
end
@kernel filled_up(q::V, y::V) = begin
    lp::Float64 = begin
        x, w, s = q .+ 0.0, zeros(length(q)), 0.0
        for t in eachindex(y)
            for j in eachindex(q)
                w[j] = x[j]^2 * y[t] / 4 + q[j]
            end
            x .= w
            s += log(abs2(x[1]) + 1)
        end
        s + sum(x)
    end
end
# Each pass makes the next vector and writes into it, before it hands it on. Both are refused.
@kernel made_and_filled(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q .+ 0.0, 0.0
        for t in eachindex(y)
            next = similar(q)
            for j in eachindex(q)
                next[j] = x[j]^2 * y[t] / 4 + q[j]
            end
            x = next
            s += log(abs2(x[1]) + 1)
        end
        s + sum(x)
    end
end
@kernel copied_and_changed(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q .+ 0.0, 0.0
        for t in eachindex(y)
            next = copy(x)
            next[1] = sin(x[1]) + y[t] * q[1]
            x = next
            s += x[1] * x[end]
        end
        s + sum(abs2, x)
    end
end
@kernel updated(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x .*= 0.5
            x .+= y[t] .* sin.(q)
        end
        sum(abs2, x)
    end
end
# The two vectors change places in every pass.
@kernel two_vectors(q::V, y::V) = begin
    lp::Float64 = begin
        a, b = q .+ 0.0, q .* q
        for t in eachindex(y)
            a, b = b, cos.(a) .+ y[t] .* b
        end
        sum(a) - sum(abs2, b)
    end
end
@kernel in_a_loop(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for k in 1:3
            x = q .* k
            for t in eachindex(y)
                x = tanh.(x) .+ y[t]
            end
            s += sum(abs2, x)
        end
        s
    end
end
# Nothing is carried but a number. The way back needs an array of every pass.
@kernel array_again(q::V, y::V) = begin
    lp::Float64 = begin
        x = 0.1
        for t in eachindex(y)
            c = exp(x / 10)
            a = c .* q
            x = sum(abs2, a) * y[t] / 10
        end
        x
    end
end
@kernel array_of_data(q::V, y::V) = begin
    lp::Float64 = begin
        x = q[1]
        for t in eachindex(y)
            c = exp(x / 10)
            a = c .* y
            x = sum(abs2, a) / 100
        end
        x
    end
end

@kernel in_one_arm(q::V, y::V) = begin
    lp::Float64 = begin
        x = q .+ 1.0
        for t in eachindex(y)
            if y[t] > 0
                x .= x .* y[t]
            end
            x = x .- 0.1
        end
        sum(abs2, x)
    end
end
# A vector of whole numbers, and a tuple with a vector in it.
@kernel counted(q::V, y::V) = begin
    lp::Float64 = begin
        c, s = zeros(Int, length(q)), 0.0
        for t in eachindex(y)
            c = c .+ t
            s += sum(c .* q) * y[t]
        end
        s
    end
end
@kernel in_state(q::V, y::V) = begin
    lp::Float64 = begin
        state = (x = q .* q, total = 0.0)
        for t in eachindex(y)
            x = state.x .* y[t] .+ q
            state = (x = x, total = state.total + sum(x))
        end
        state.total + sum(state.x)
    end
end
@kernel shifted(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = x .* y[t] .+ w
        end
        sum(abs2, x)
    end
end
@kernel smooth32(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = begin
        x, s = q .* 2.0f0, 0.0f0
        for t in eachindex(y)
            x = 0.5f0 .* x .+ y[t]
            s -= sum(abs2, x) / 2
        end
        s
    end
end

# A shader computes with 32 bits. The densities of these print for WebGPU.
@kernel by_entry32(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = begin
        x, s = q .* 2.0f0, 0.0f0
        for t in eachindex(y)
            x = 0.5f0 .* x .+ y[t]
            s -= x[1]^2 / 2
        end
        s
    end
end
@kernel updated32(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = begin
        x = q .* 2.0f0
        for t in eachindex(y)
            x .= x .* y[t] .+ q
        end
        sum(abs2, x)
    end
end
@kernel scanned32(q::Vector{Float32}, y::Vector{Float32}) = begin
    seen = scan(y; init = q .* 2.0f0) do x, yt
        next = 0.5f0 .* x .+ yt
        (next, sum(abs2, next))
    end
    lp::Float32 = sum(seen)
end

# What was computed from the vector before the loop keeps the numbers from before.
@kernel read_before(q::V, y::V) = begin
    lp::Float64 = begin
        a = 2 .* q
        e = exp.(a)
        for t in eachindex(y)
            a .= a .* y[t] .+ 1.0
        end
        sum(log1p.(e)) + sum(a)
    end
end

# `x .= w` copies: what is written into one of the two later does not show in the other.
@kernel filled_from_a_name(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        w = x .* 2
        x .= w
        w[1] = 5.0
        sum(abs2, x) + sum(w) * sum(y)
    end
end
@kernel filled_in_a_pass(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = copy(q), 0.0
        for t in eachindex(y)
            w = x .* y[t] .+ 0.5
            x .= w
            x .+= q[1]
            s += sum(w) * x[1]
        end
        s + sum(abs2, x)
    end
end
@kernel filled_with_its_size(q::V, y::V) = begin
    lp::Float64 = begin
        w = y .+ y
        x = q[1] .* w
        x .= w
        sum(x) * q[1]
    end
end
# Filled from an array whose size only the run knows, and written into again.
@kernel filled_twice(q::V, y::V, z::V) = begin
    lp::Float64 = begin
        x = q .+ 0.0
        x .= z
        x .*= q[1]
        for t in eachindex(y)
            x .= z
            x .+= y[t] .* q
        end
        sum(abs2, x) + sum(z)
    end
end
@kernel seen_between_two(q::V, y::V) = begin
    lp::Float64 = begin
        x = q .+ 0.0
        x .= y
        u = view(x, 1:2)
        x .*= q[1]
        sum(u) + sum(x)
    end
end
@kernel named_between_two(q::V, y::V) = begin
    lp::Float64 = begin
        x = q .+ 0.0
        x .= y
        u = x
        x .*= q[1]
        sum(u) + sum(x)
    end
end
# One work array for two loops.
@kernel one_work_array(q::V, y::V) = begin
    lp::Float64 = begin
        x, w = q .+ 0.0, zeros(length(q))
        for t in eachindex(y)
            for j in eachindex(q)
                w[j] = x[j] * y[t] / 4 + q[j]
            end
            x .= w
        end
        s = sum(abs2, x)
        for t in eachindex(y)
            for j in eachindex(q)
                w[j] = x[j]^2 / 4 + y[t] * q[j]
            end
            x .= w
        end
        s + sum(x)
    end
end
@kernel of_another_size(q::V, y::V) = begin
    lp::Float64 = begin
        x, w = q .+ 0.0, zeros(length(q) + 1)
        for t in eachindex(y)
            w[1] = x[1] * y[t]
            x .= w
        end
        sum(x)
    end
end
@kernel matrix_of_another_size(q::V, w::V, A::M) = begin
    lp::Float64 = begin
        m, s = w .* q', 0.0
        for t in 1:2
            s += sum(m)
            m .= A
        end
        s + sum(m)
    end
end
# What a pass calls the vector is gone after the loop.
@kernel filled_after_the_loop(q::V, y::V) = begin
    lp::Float64 = begin
        x = q .+ 0.0
        for t in eachindex(y)
            w = x .* y[t]
            x = w
        end
        x .= x .* 2.0
        sum(abs2, x)
    end
end

# The pass writes into a vector that no other name has: `b` starts with a copy, and the two
# work arrays change places.
@kernel starts_with_a_copy(q::V, y::V) = begin
    lp::Float64 = begin
        a = copy(q)
        b = copy(a)
        for t in eachindex(y)
            x = b
            b = q .* y[t]
            x .= 2 .* x
        end
        sum(abs2, a) + sum(abs2, b)
    end
end
@kernel change_places(q::V, y::V) = begin
    lp::Float64 = begin
        now, next = copy(q), zeros(length(q))
        for t in eachindex(y)
            next .= sin.(now) .+ y[t] .* q
            now, next = next, now
        end
        sum(abs2, now) + sum(next)
    end
end

# A law and one of its methods have names beside the loop.
@kernel beside_a_law(q::V, y::V) = begin
    lp::Float64 = begin
        law = normal(q[1], 2.0)
        density = law.logpdf
        x = copy(q)
        for t in eachindex(y)
            x .= x ./ 2 .+ y[t]
        end
        density(0.3) + sum(abs2, x)
    end
end

# --- a hidden Markov model whose states share one vector of log weights ---

@kernel hmm_in_place(q::V, y::V, moves::M) = begin
    seen::Float64 = let alpha = -(y[1] .- q) .^ 2 ./ 2, work = similar(q)
        for t in 2:length(y)
            for j in 1:length(q)
                work[j] = logsumexp(alpha .+ moves[:, j]) - (y[t] - q[j])^2 / 2
            end
            alpha .= work
        end
        logsumexp(alpha)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
@kernel hmm_carried(q::V, y::V, moves::M) = begin
    seen::Float64 = let alpha = -(y[1] .- q) .^ 2 ./ 2
        for t in 2:length(y)
            alpha = vec(logsumexp(alpha .+ moves; dims = 1)) .- (y[t] .- q) .^ 2 ./ 2
        end
        logsumexp(alpha)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
# One number per row: the array of a pass comes back as a column.
@kernel hmm_by_rows(q::V, y::V, moves::M) = begin
    seen::Float64 = let alpha = -(y[1] .- q) .^ 2 ./ 2
        for t in 2:length(y)
            alpha = vec(logsumexp(alpha .+ moves; dims = 2)) .- (y[t] .- q) .^ 2 ./ 2
        end
        logsumexp(alpha)
    end
    lp::Float64 = seen - sum(abs2, q) / 2
end
@kernel squares_of_rows(q::V, y::V, moves::M) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = cos.(vec(sum(x .* moves; dims = 2) .^ 2) ./ 20) .+ y[t] .* q
        end
        sum(abs2, x)
    end
end
@kernel hmm_scan(q::V, y::V, moves::M) = begin
    start = -(y[1] .- q) .^ 2 ./ 2
    seen = scan(y[2:end]; init = start) do alpha, yt
        next = vec(logsumexp(alpha .+ moves; dims = 1)) .- (yt .- q) .^ 2 ./ 2
        (next, logsumexp(next))
    end
    lp::Float64 = seen[end] - sum(abs2, q) / 2
end

# The slope of `X` is made in the loop's own statement, by a call with a dot.
@kernel matrix_by_entry(q::V, X::M) = begin
    lp::Float64 = begin
        A, s = X .* q[1], 0.0
        for i in 1:size(A, 1)
            s += A[i, end]^2 * q[end]
        end
        s
    end
end
# The slopes of `x` and of `z` are both `A`.
@kernel two_results(q::V, x::V, z::V, y::V) = begin
    (s, A) = begin
        A = y .* q[1]
        t = 0.0
        for i in 1:length(y)
            t += A[i]^2
        end
        (t + dot(A, x), A)
    end
    lp::Float64 = s + sum(A .* z)
end

# --- refused ---
# A list of indices that is written into after `v = x[k]`: `x[k]` gives other entries on the way back.
@kernel index_written_later(q::V, y::V, x::V) = begin
    lp::Float64 = begin
        k, c = collect(1:length(q)), 0.0
        for a in y
            v = x[k]
            c = tanh(c * a + sum(v .* q))
            k[1] = 2
        end
        c
    end
end
# And one that the pass computes: computed again, it would lack the write.
@kernel index_computed_then_written(q::V, y::V, x::V, j::Vector{Int}) = begin
    lp::Float64 = begin
        c = 0.0
        for a in y
            k = j .+ 0
            k[1] = 2
            v = x[k]
            c = tanh(c * a + sum(v .* q))
        end
        c
    end
end
# These two are right: the list is at rest in the loop, and a single index is kept.
@kernel index_at_rest(q::V, y::V, x::V) = begin
    lp::Float64 = begin
        k, c = collect(1:length(q)), 0.0
        k[1] = 2
        for a in y
            v = x[k]
            c = tanh(c * a + sum(v .* q))
        end
        c
    end
end
@kernel entry_of_a_computed_index(q::V, y::V, x::V, j::Vector{Int}) = begin
    lp::Float64 = begin
        c = 0.0
        for a in y
            k = j .+ 0
            k[1] = 2
            c = tanh(c * a + x[k[1]] * q[1] + x[k[2]] * q[2])
        end
        c
    end
end

@kernel grows(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = [x; y[t]]
        end
        sum(x)
    end
end
@kernel grows_in_front(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            longer = vcat(y[t], x)
            x = 2 .* longer
        end
        sum(x)
    end
end
@kernel grows_twice(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            once = [x; y[t]]
            x = [once; q]
        end
        sum(x)
    end
end
@kernel grows_in_a_scan(q::V, y::V) = begin
    seen = scan(y; init = q) do x, yt
        next = [x; yt]
        next, sum(next)
    end
    lp::Float64 = sum(seen)
end
# `z` has to be as long as `g`, which is longer than `z`.
@kernel longer_than_itself(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            z = q[1] .* w
            g = [z; y[t]]
            x = g .+ z
        end
        sum(x)
    end
end
# The length stays: a window that moves on.
@kernel moves_on(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = copy(q), 0.0
        for t in eachindex(y)
            x = [x[2:end]; q[1] * y[t]]
            s += sum(abs2, x) * y[t]
        end
        s + sum(x)
    end
end
@kernel moves_back(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = [y[t] * sum(abs2, x) / 4; x[1:end-1]]
        end
        sum(abs2, x)
    end
end
# The way back needs two parts of the vector that a pass makes.
@kernel steps_of_a_path(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = copy(q), 0.0
        for t in eachindex(y)
            x = x .* y[t] .+ q
            s += sum(abs2, x[2:end] .- x[1:end-1])
        end
        s + sum(x)
    end
end
# `z .= …` gives `z` a new vector, so the part keeps its numbers.
@kernel part_before_a_write(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for t in eachindex(y)
            z = q .* y[t]
            a = z[1:end]
            z .= z .* 3
            s += sum(abs2, a) + sum(abs2, z)
        end
        s
    end
end
# Made again on the way back, `z` would lack the 3 that the pass has written into it.
@kernel part_after_a_write(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            z = y .* t
            z[1] = 3.0
            x = x .* z[1:end]
        end
        sum(x)
    end
end
# Julia computes these initial values before the positional expression that follows.
@kernel read_before_fill(q::V) = begin
    lp::Float64 = begin
        x = q .* 2
        sum(init = x[1], (x .= q[1]; x))
    end
end
@kernel set_before_product(q::V) = begin
    lp::Float64 = begin
        x = q .* 2
        t = 1.0
        sum(init = (t = 2.0; 1.0), x .* t)
    end
end
# Only the data says that the next vector is shorter.
@kernel gets_shorter(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = x[1:end-1]
        end
        sum(abs2, x) * sum(y)
    end
end
# After the first pass `z` has the vector that `x` is written into.
@kernel two_names(q::V, y::V) = begin
    lp::Float64 = begin
        x, z = copy(q), copy(q)
        for t in eachindex(y)
            z = x
            x .= x .* y[t]
        end
        sum(x) + sum(z)
    end
end
# The same by a view, by a name that a `let` hides, and by names that the last pass gave.
@kernel view_handed_on(q::V, y::V) = begin
    lp::Float64 = begin
        x, z, s = copy(q), copy(q), 0.0
        for t in eachindex(y)
            x .= x .* y[t]
            s += sum(z)
            z = vec(x)
        end
        s
    end
end
@kernel hidden_by_let(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        z = x
        let z = 0.0
            x .= 2 .* x
        end
        sum(z) + sum(y)
    end
end
@kernel one_after_the_loop(q::V, y::V) = begin
    lp::Float64 = begin
        x, z = copy(q), copy(q)
        for t in eachindex(y)
            x = x .* y[t]
            z = x
        end
        x .= 2 .* x
        sum(z)
    end
end
# If no pass runs, the two still have one vector.
@kernel one_without_a_pass(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        z = x
        for t in eachindex(y)
            x = x .* y[t]
        end
        x .= 2 .* x
        sum(z)
    end
end
# The first pass writes into `a`, by a name that the pass gives.
@kernel one_before_the_loop(q::V, y::V) = begin
    lp::Float64 = begin
        a = copy(q)
        b = a
        for t in eachindex(y)
            x = b
            b = q .* y[t]
            x .= 2 .* x
        end
        sum(a) + sum(b)
    end
end
# From the second pass on `x` is the vector that `w` is.
@kernel one_since_the_last_pass(q::V, y::V) = begin
    lp::Float64 = begin
        x, z, s = copy(q), copy(q), 0.0
        for t in eachindex(y)
            w = z
            z = q .* y[t]
            w .= 2 .* w
            s += sum(x)
            x = z
        end
        s
    end
end
# Two views of an array that has no name any more.
@kernel two_views(q::V, y::V) = begin
    lp::Float64 = begin
        x, z = copy(q), copy(q)
        for t in eachindex(y)
            w = x .* y[t]
            x = vec(w)
            z = view(w, 1:length(w))
        end
        x .= 2 .* x
        sum(z)
    end
end
@kernel part_of_a_tuple(q::V, y::V) = begin
    lp::Float64 = begin
        p, z = (copy(q), 0.0), copy(q)
        for t in eachindex(y)
            x = p[1] .* y[t]
            p = (x, 1.0)
            z = x
        end
        x = p[1]
        p = 0.0
        x .= 2 .* x
        sum(z)
    end
end
# The sum of a list or a tuple with one array is that array.
@kernel sum_of_a_list(q::V, y::V, ys::Vector{V}) = begin
    lp::Float64 = begin
        x = sum(ys)
        z = ys[1]
        for t in eachindex(y)
            x = x .* q[1]
        end
        x .= 2 .* x
        sum(z) + sum(x) * q[2]
    end
end
@kernel sum_of_a_tuple(q::V, y::V, one::Tuple{V}) = begin
    lp::Float64 = begin
        x = sum(one)
        for t in eachindex(y)
            x = x .* q[1]
        end
        x .= 2 .* x
        sum(one[1]) + sum(x) * q[2]
    end
end
# The next pass writes into what `z` shows.
@kernel shows_a_work_array(q::V, y::V) = begin
    lp::Float64 = begin
        work, z, s = zeros(length(q)), copy(q), 0.0
        for t in eachindex(y)
            for j in eachindex(q)
                work[j] = q[j] * y[t]
            end
            s += sum(z)
            z = vec(work)
        end
        s
    end
end
@kernel in_a_tuple(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        pair = (x, 1.0)
        x .= x .* y[1]
        sum(x) + sum(pair[1])
    end
end
@kernel through_a_view(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        seen = view(x, 1:1)
        x .= x .* y[1]
        sum(x) + sum(seen)
    end
end
@kernel entry_of_carried(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        for t in eachindex(y)
            x = x .* 2.0
            x[1] = y[t]
        end
        sum(x)
    end
end

# In Julia the first pass writes into the memory of `x`, which `e` was made from.
@kernel writes_into_the_start(q::V) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        a = x
        for i in eachindex(a)
            a[i] = 3.0
            a = a .+ 0.0
        end
        sum(log1p.(e)) + sum(a)
    end
end

# What a function called with a dot does with numbers alone is written once, for an array
# that is not empty. A column is asked for that where it stands.
less_log(x, s) = x / s - log(s)
@kernel column_in_a_function(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q .* 2.0, 0.0
        for t in eachindex(y)
            x .= x .* y[t]
            s += sum(less_log.(x, q[1]))
        end
        s
    end
end

# Written over by a function that is handed the array.
fill_it(w, t) = (w .= t; sum(w))
@kernel filled_by_a_function(q::V) = begin
    lp::Float64 = begin
        w = zeros(2)
        s = fill_it(w, q[1])
        s + sum(w)
    end
end
# The same with a function whose source is recorded, `w .= t` as it is written.
ReactiveKernels.@traceable fill_recorded(w, t) = (w .= t; sum(w))
@kernel filled_by_a_recorded_function(q::V) = begin
    lp::Float64 = begin
        w = zeros(2)
        s = fill_recorded(w, q[1])
        s + sum(w)
    end
end
# The same behind a step for which Julia finds no type, so that it is not known what that calls.
ReactiveKernels.@traceable fill_behind(w, y, m, t) = (a = sum(w .* normal(m, 1.0).logpdf.(y)); w .= t; a + sum(w))
ReactiveKernels.@traceable store_behind(w, y, m, t) = (a = sum(w .* normal(m, 1.0).logpdf.(y)); w[1] = t; a + sum(w))
@kernel filled_behind_a_step(q::V, y::V) = begin
    lp::Float64 = begin
        w = ones(2)
        s = fill_behind(w, y, q[2], q[1])
        s + sum(w)
    end
end
@kernel stored_behind_a_step(q::V, y::V) = begin
    lp::Float64 = begin
        w = ones(2)
        s = store_behind(w, y, q[2], q[1])
        s + sum(w)
    end
end

# One number written into all of an array that the statement has made: into a copy whose
# old values the gradient needs too, and in a loop.
@kernel one_number(q::V, y::V) = begin
    lp::Float64 = begin
        x = copy(q)
        a = sum(x .* x)
        x .= sum(y) * q[1]
        a + sum(x .* q)
    end
end
@kernel one_number_a_pass(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = q .* 2.0, 0.0
        for t in eachindex(y)
            s += sum(x .* q)
            x .= s * y[t]
        end
        s + sum(x)
    end
end

# A statement that writes into the array of another one, under a name of its own.
handed_back(x) = x
@kernel another_statements_array(q::V) = begin
    w = q .* 2.0
    s::Float64 = begin
        v = handed_back(w)
        v[1] = q[1]
        sum(v)
    end
    lp::Float64 = s + sum(w)
end
# Written as `(w, 1.0)[1]`, `@kernel` refuses it itself.
first_part(x) = x[1]
@kernel another_statements_part(q::V) = begin
    w = q .* 2.0
    s::Float64 = begin
        v = first_part((w, 1.0))
        v[1] = q[1]
        sum(v)
    end
    lp::Float64 = s + sum(w)
end

# A column and a row of an active matrix, outside of any loop.
@kernel columns_and_rows(q::M, y::V) = begin
    column = q[:, 2]
    lp::Float64 = sum(column .* q[:, 1]) + logsumexp(q[:, 2]) + sum(abs2, q[1, :]) * y[1]
end
# The same reads in what JavaScript has.
@kernel column_and_row(q::M, y::V) = begin
    lp::Float64 = sum(q[:, 2] .* q[:, 1]) + sum(q[:, 3]) + sum(abs2, q[1, :]) * y[1]
end
# --- a matrix that a loop carries, and a scan that gives vectors ---------------------------
# The last rows, newest first: `m[d, :]` is the row of `d` passes ago.
@kernel shifts_rows(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        m = w .* q'
        s = 0.0
        for t in 1:length(y)
            now = transpose(m) * w .* y[t]
            s += sum(now .* m[1, :])
            m = vcat(permutedims(now), m[1:end-1, :])
        end
        s + sum(m)
    end
end
@kernel scales_a_matrix(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        m = w .* q'
        for t in 1:length(y)
            m = m .* y[t] .+ m[1, 1]
        end
        sum(abs2, m)
    end
end
@kernel moves_two(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        m, v = w .* q', w .* q[1]
        for t in 1:length(y)
            v = m * q .+ v .* y[t]
            m = m .+ v .* q'
        end
        sum(m) + sum(v)
    end
end
@kernel turns_over(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        m = w .* q'
        for t in 1:length(y)
            m = permutedims(m) .* y[t]
        end
        sum(m .* m)
    end
end
@kernel scans_vectors(q::V, y::V, w::V) = begin
    xs = scan(y, Ref(w); init = q) do v, yt, w
        new = v .* yt .+ v[1]
        (new, new .* new)
    end
    lp::Float64 = sum(abs2, reduce(hcat, xs))
end
# What a step gives is what it hands on, or what was handed to it.
@kernel scans_what_it_carries(q::V, y::V, w::V) = begin
    xs = scan(y, Ref(w); init = q) do v, yt, w
        new = v .* yt .+ w[1]
        (new, new)
    end
    olds = scan(y; init = q) do v, yt
        (v .* yt, v)
    end
    lp::Float64 = sum(abs2, reduce(hcat, xs)) + sum(abs2, reduce(hcat, olds) .+ y[1])
end
@kernel scans_a_matrix(q::V, y::V, w::V) = begin
    start = w .* q'
    xs = scan(y, Ref(w); init = (; m = start, total = q, scale = q)) do carry, yt, w
        out = carry.scale .* vec(sum(carry.m .* w; dims = 1))
        next = vcat(permutedims(out .* yt), carry.m[1:(length(w) - 1), :])
        ((; m = next, total = carry.total .+ carry.m[1, :], scale = carry.scale), out .+ carry.total)
    end
    each = permutedims(reduce(hcat, xs))
    lp::Float64 = sum(each .* y)
end
@kernel scans_and_reads(q::V, y::V, w::V) = begin
    xs = scan(y; init = q) do v, yt
        (v .* yt, v .+ yt)
    end
    lp::Float64 = begin
        s = 0.0
        for x in xs
            s += sum(x)^2
        end
        s
    end
end
# --- an entry that is read back where it was just written ----------------------------------
# The Cholesky factor of a correlation matrix, row by row.
@kernel triangle(q::V, K::Int) = begin
    lp::Float64 = begin
        L = zeros(K, K); k = 1
        for i in 2:K
            s = 0.0
            for j in 1:(i - 1)
                L[i, j] = q[k] * sqrt(1.0 - s)
                s += L[i, j] * L[i, j]
                k += 1
            end
            L[i, i] = sqrt(1.0 - s)
        end
        sum(L)
    end
end
ReactiveKernels.@traceable triangle_again(z, K) = begin
    L = zeros(K, K)
    L[1, 1] = 1.0
    k = 1
    for i in 2:K
        L[i, 1] = z[k]
        s = z[k] * z[k]
        k += 1
        for j in 2:(i - 1)
            L[i, j] = z[k] * sqrt(1.0 - s)
            s += L[i, j] * L[i, j]
            k += 1
        end
        L[i, i] = sqrt(1.0 - s)
    end
    L
end
@kernel triangle_in_a_function(q::V, K::Int) = begin
    L::Matrix{Float64} = triangle_again(q, K)
    lp::Float64 = sum(L) + sum(log.(diag(L)))
end
# Another entry is written in between, in the first pass the same one.
@kernel written_again_between(q::V, y::V) = begin
    lp::Float64 = begin
        x, s = zeros(length(y)), 0.0
        for t in 1:length(y)
            x[1] = q[1] * y[t]
            x[t] = q[1]^2
            s += x[1]
        end
        s + sum(x)
    end
end
end

const VK = VectorKernels
vectors_series(n) = [0.4 * sin(1.7k) + 0.3 for k in 1:n]
vectors_moves(n) = [log((1 + (i == j) + i / 7) / n) for i in 1:n, j in 1:n]
# Taken for their other parameters, and refused for these.
const NOT_TAKEN = ((VK.turns_over, :y), (VK.scans_what_it_carries, :w), (VK.scans_a_matrix, :y))
# `permutedims(v)` shows the vector `v` as a row, for which the core makes a header of 96 bytes in
# every call where `v` is an input or comes from a pass. The density has the same bytes.
const ROWS_OF_A_VECTOR = (VK.shifts_rows, VK.scans_a_matrix)
const VECTORS = [
    [(k, active, (n, m) -> (vectors_series(m), vectors_series(n) .- 0.2)) for k in (VK.smooth, VK.last_only, VK.by_entry,
        VK.filled_up, VK.updated, VK.two_vectors, VK.array_again, VK.array_of_data, VK.in_one_arm, VK.counted, VK.in_state, VK.read_before,
        VK.filled_from_a_name, VK.filled_in_a_pass, VK.filled_after_the_loop, VK.one_work_array,
        VK.starts_with_a_copy, VK.change_places, VK.beside_a_law, VK.column_in_a_function, VK.one_number,
        VK.one_number_a_pass, VK.moves_on, VK.moves_back, VK.steps_of_a_path,
        VK.starts_from_a_sum, VK.starts_from_a_sum_beside_a_vector, VK.starts_from_a_number) for active in (:q, :y)];
    [(VK.matrix_by_entry, active, (n, m) -> (vectors_series(m), [sin(1.3i) + 0.2j for i in 1:n, j in 1:m])) for active in (:q, :X)];
    (VK.filled_with_its_size, :q, (n, m) -> (vectors_series(m), vectors_series(n)));
    [(VK.filled_twice, active, (n, m) -> (vectors_series(m), vectors_series(n) .- 0.2, cos.(vectors_series(m)))) for active in (:q, :y, :z)];
    [(k, active, (n, m) -> (vectors_series(m), vectors_series(max(n, k === VK.hmm_scan ? 2 : 1)), vectors_moves(m)))
        for k in (VK.hmm_in_place, VK.hmm_carried, VK.hmm_by_rows, VK.squares_of_rows, VK.hmm_scan) for active in (:q, :y, :moves)];
    [(k, active, (n, m) -> (vectors_series(m), vectors_series(k in (VK.scans_vectors, VK.scans_what_it_carries, VK.scans_a_matrix) ? max(n, 1) : n) .- 0.2,
            cos.(vectors_series(k === VK.turns_over ? m : m + 1))))
        for k in (VK.shifts_rows, VK.scales_a_matrix, VK.moves_two, VK.turns_over, VK.scans_vectors, VK.scans_what_it_carries, VK.scans_a_matrix, VK.scans_and_reads)
        for active in (:q, :y, :w) if !(active === :w && k in (VK.scans_vectors, VK.scans_and_reads)) && !((k, active) in NOT_TAKEN)];
    [(k, :q, (n, m) -> (K = clamp(n, k === VK.triangle ? 0 : 1, 4); (vectors_series(K * (K - 1) ÷ 2) ./ 2, K))) for k in (VK.triangle, VK.triangle_in_a_function)];
    [(VK.written_again_between, active, (n, m) -> (vectors_series(m), vectors_series(n) .- 0.2)) for active in (:q, :y)]
]
vectors_central(f, args, k; h = 1e-5) = map(LinearIndices(args[k])) do i
    moved(h) = (x = copy(args[k]); x[i] += h; f(args[1:k-1]..., x, args[k+1:end]...))
    (moved(h) - moved(-h)) / 2h
end
vectors_near(a, b, tolerance) = size(a) == size(b) && all(abs.(a .- b) .<= tolerance .* (1 .+ abs.(b)))
vectors_bytes(f::F, args) where {F} = (f(args...); f(args...); @allocated f(args...))
# Hidden Markov models once more where some logarithms are `-Inf`: nothing leads to state 2, or
# each state leads only to itself and the next. By rows, `moves[j, i]` leads from i to j.
const HIDDEN = (VK.hmm_in_place, VK.hmm_carried, VK.hmm_by_rows, VK.hmm_scan)
vectors_leads(which, i, j) = which === :all || (which === :never ? j != 2 : j in (i, i + 1))
vectors_shut(kernel, (q, y, moves), which) = (q, y, [vectors_leads(which, (kernel === VK.hmm_by_rows ? (j, i) : (i, j))...) ? moves[i, j] : -Inf
    for i in axes(moves, 1), j in axes(moves, 2)])

@testset "vectors: $(kernel.want_names[end]) of $k, in $active" for (k, (kernel, active, inputs)) in enumerate(VECTORS)
    ours = prepare(gradient_kernel(kernel; active, want = :lp))
    density = prepare(extract(kernel; want = :lp))
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)
    at = findfirst(==(active), kernel.have_names)
    for n in (0, 1, 2, 7), m in (1, 3), which in (kernel in HIDDEN && n > 1 && m > 1 ? (:all, :never, :forward) : (:all,))
        args = which === :all ? inputs(n, m) : vectors_shut(kernel, inputs(n, m), which)
        value, slope = ours(args...)
        theirs = ask_enzyme(enzyme, args...)
        @test vectors_near(value, density(args...), 1e-13)
        theirs === nothing || @test vectors_near(value, first(theirs), 1e-13)
        true_ones = vectors_central(density, args, at)
        @test vectors_near(slope, true_ones, 1e-6)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-6)
        reused = prepare_nonallocating(gradient_kernel(kernel; active, want = :lp), args...)
        again, slopes = reused(args...)
        @test vectors_near(again, value, 1e-13) && vectors_near(slopes, slope, 1e-12)
        @test vectors_bytes(reused, args) == 0 || kernel in ROWS_OF_A_VECTOR && vectors_bytes(prepare_nonallocating(extract(kernel; want = :lp), args...), args) > 0
    end
end

# Enzyme brings methods for Julia's functions with it. Where a line has no module that is known, as in a `scan` or beside a bare call, those of
# every package that is loaded count as the author's. The gradient is the same as without Enzyme, and does not copy its columns.
@kernel vectors_beside_a_bare_call(q::Vector{Float64}, y::Vector{Float64}) = begin
    z = cumsum(y)
    lp::Float64 = begin
        x = copy(q)
        for t in 1:3; x = x .* sin.(x) .+ z; end
        sum(x)
    end
end
@testset "vectors: a column is read through a view beside Enzyme: $name" for (name, kernel) in ((:scans_vectors, VK.scans_vectors), (:beside_a_bare_call, vectors_beside_a_bare_call))
    @test length(collect(eachmatch(r"\bview\(", string(code_expr(gradient_kernel(kernel; active = :q, want = :lp)))))) == 5
end

@testset "vectors: two slopes with the same numbers are two arrays" begin
    g = gradient_kernel(VK.two_results; active = (:q, :x, :z), want = :lp)
    args = ([0.7, 0.2], [0.1, -0.4, 0.3], [1.0, 0.5, -2.0], [0.6, -1.1, 0.9])
    for ours in (prepare(g), prepare_nonallocating(g, args...))
        value, q_bar, x_bar, z_bar = ours(args...)
        @test vectors_near(q_bar, vectors_central(prepare(extract(VK.two_results; want = :lp)), args, 1), 1e-6)
        @test x_bar == z_bar == 0.7 .* args[4] && x_bar !== z_bar
    end
end

@testset "vectors: no entry, `NaN`, other sizes and 32 bits" begin
    f(kernel, active = :q) = prepare(gradient_kernel(kernel; active, want = :lp))
    none = Float64[]
    for kernel in (VK.smooth, VK.last_only, VK.updated, VK.two_vectors, VK.in_state), y in (none, [0.5, 1.0])
        @test f(kernel)(none, y) == (0.0, none)
        @test f(kernel, :y)(none, y) == (0.0, zero(y))
    end
    value, slope = f(VK.smooth)([0.3, NaN], [0.5, 1.0])
    @test isnan(value) && isfinite(slope[1]) && isnan(slope[2])
    # Each pass checks the sizes, so nothing is checked where there is no pass.
    @test_throws DimensionMismatch f(VK.shifted)([0.3, 0.4], [1.0], [1.0, 2.0, 3.0])
    @test f(VK.shifted)([0.3, 0.4], none, [1.0, 2.0, 3.0]) == (0.25, [0.6, 0.8])
    q, y = Float32[0.3, -0.4], Float32[0.5, 1, -2]
    value, slope = f(VK.smooth32)(q, y)
    there = f(VK.smooth)(Float64.(q), Float64.(y))
    @test value isa Float32 && slope isa Vector{Float32} && value ≈ there[1] && slope ≈ there[2]
end

@testset "vectors: a column and a row of an active matrix" begin
    q, y = [0.3 -0.2 1.1; 0.7 0.4 -0.6], [1.5]
    ours = prepare(gradient_kernel(VK.columns_and_rows; active = :q, want = :lp))
    value, slope = ours(q, y)
    reference, slopes = ad_value_and_gradient_kernel(VK.columns_and_rows, AutoEnzyme(); active = :q, want = :lp)(q, y)
    share = exp.(q[:, 2]) ./ sum(exp, q[:, 2])
    by_hand = [q[:, 2] (q[:, 1] .+ share) zeros(2)]
    by_hand[1, :] .+= 2 .* y[1] .* q[1, :]
    at_hand = sum(q[:, 2] .* q[:, 1]) + log(sum(exp, q[:, 2])) + sum(abs2, q[1, :]) * y[1]
    @test vectors_near(value, at_hand, 1e-14)
    @test vectors_near(value, reference, 1e-14)
    @test vectors_near(slope, by_hand, 1e-14)
    like_enzyme((slope,), (slopes,), (by_hand,); tolerance = 1e-14)
    reused = prepare_nonallocating(gradient_kernel(VK.columns_and_rows; active = :q, want = :lp), q, y)
    @test vectors_bytes(reused, (q, y)) == 0
    @test_throws BoundsError ours(q[:, 1:1], y)
end

@testset "vectors: a costly array of a pass is made once" begin
    source(kernel) = string([r.source for r in gradient_kernel(kernel; active = :q, want = :lp).graph.recipes])
    for kernel in (VK.hmm_in_place, VK.hmm_carried, VK.hmm_scan)
        @test length(collect(eachmatch(r"logsumexp(_of_columns)?\((with|view)", source(kernel)))) <= 2
        # No column is copied in a pass, only one that leaves the statement.
        @test !occursin(r"= \w+\[:, [a-z]", source(kernel))
    end
end

@testset "vectors: a matrix of another size in the next pass, and no pass" begin
    of(kernel) = prepare(gradient_kernel(kernel; active = :q, want = :lp))
    args = ([0.4, 0.3], [0.5], [0.2, 0.7, 0.1])
    @test_throws DimensionMismatch of(VK.turns_over)(args...)
    # A row where a column was has as many numbers.
    @test_throws DimensionMismatch of(VK.turns_over)([0.4], [0.5], [0.2, 0.7, 0.1])
    for kernel in (VK.scans_vectors, VK.scans_a_matrix)
        @test_throws "reducing over an empty collection" prepare(extract(kernel; want = :lp))([0.4, 0.3], Float64[], [0.2, 0.7, 0.1])
        @test_throws "reducing over an empty collection" of(kernel)([0.4, 0.3], Float64[], [0.2, 0.7, 0.1])
    end
end

@testset "vectors: a write of another size" begin
    ours = prepare(gradient_kernel(VK.of_another_size; active = :q, want = :lp))
    @test_throws DimensionMismatch ours([0.3, 0.4], [1.0])
    @test_throws DimensionMismatch prepare(extract(VK.of_another_size; want = :lp))([0.3, 0.4], [1.0])
    @test ours([0.3, 0.4], Float64[]) == (0.7, [1.0, 1.0])
    # A matrix of one row where one of one column was has as many numbers.
    of_a_matrix = prepare(gradient_kernel(VK.matrix_of_another_size; active = :q, want = :lp))
    @test_throws DimensionMismatch of_a_matrix([0.5], [1.0, 2.0], [3.0 4.0])
    @test_throws DimensionMismatch prepare(extract(VK.matrix_of_another_size; want = :lp))([0.5], [1.0, 2.0], [3.0 4.0])
    @test of_a_matrix([0.5], [1.0, 2.0], [3.0; 4.0;;]) == (15.5, [3.0])
end

@testset "vectors: what a pass hands on is copied once" begin
    gradient = gradient_kernel(VK.filled_up; active = :q, want = :lp)
    loop = string(only(r.source for r in gradient.graph.recipes if occursin("for k", string(r.source))))
    # `x .= w` writes `w` into the column of the next pass, and the way back reads that column.
    @test !occursin("copy(", loop) && length(collect(eachmatch(r"\[:, next\] = ", loop))) == 1
    @test !occursin("of_kind.(", loop)
end

@testset "vectors: JavaScript, $name" for name in (:smooth, :by_entry, :filled_up, :updated, :two_vectors, :in_one_arm)
    if ReactiveKernelsJS.default_node() !== nothing
        g = gradient_kernel(getfield(VK, name); active = :q, want = :lp)
        args = (vectors_series(3), vectors_series(5) .- 0.2)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        here = prepare(g)(args...)
        @test first(there) ≈ first(here) && last(there) ≈ last(here)
    end
end
@testset "vectors: JavaScript, a column and a row of a matrix" begin
    if ReactiveKernelsJS.default_node() !== nothing
        g = gradient_kernel(VK.column_and_row; active = :q, want = :lp)
        args = ([0.3 -0.2 1.1; 0.7 0.4 -0.6], [1.5])
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        here = prepare(g)(args...)
        @test first(there) ≈ first(here) && last(there) ≈ last(here)
        @test last(here) ≈ [-0.2 + 2 * 1.5 * 0.3 0.3 - 2 * 1.5 * 0.2 1 + 2 * 1.5 * 1.1; 0.4 0.7 1]
    end
end

isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "vectors: WebGPU, $name" for name in (:smooth32, :by_entry32, :updated32, :scanned32)
    kernel, q, y = getfield(VK, name), Float32[0.3, -0.4, 0.2], Float32[0.5, 1, -2, 0.7]
    wgsl_source(kernel, q, y)
    g = gradient_kernel(kernel; active = :q, want = :lp)
    source = wgsl_source(g, q, y)
    if rk_wgsl_available(source)
        for q in (q, Float32[1.5, 0, -1])
            got = rk_wgsl_evaluate(source, (; q, y), 1)
            value, slopes = prepare(g)(q, y)
            @test all(iszero, got["failures"])
            @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(got["q_bar"], slopes; rtol = 1e-4)
        end
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

# All of them stand in one matrix. One entry must not be spread over a column of two.
@testset "vectors: a vector of another length in the next pass" begin
    g = gradient_kernel(VK.gets_shorter; active = :q, want = :lp)
    for q in ([0.3, 0.4], [0.3, 0.4, 0.5], [0.3])
        @test prepare(g)(q, Float64[]) == (0, zero(q))
        @test_throws DimensionMismatch prepare(g)(q, [1.5])
        reused = prepare_nonallocating(g, q, Float64[])
        @test_throws DimensionMismatch reused(q, [1.5])
    end
    # From call to call the number of passes and the length may change.
    for kernel in (VK.moves_on, VK.moves_back)
        g = gradient_kernel(kernel; active = :q, want = :lp)
        reused = prepare_nonallocating(g, [0.3, 0.4], [1.5])
        for (q, y) in (([0.3, 0.4], [1.0, -0.5, 2.0, 0.7, 0.2]), ([0.6], [1.5, 0.5]), ([0.3, -0.4, 0.5], Float64[]))
            (value, slope), (again, slopes) = prepare(g)(q, y), reused(q, y)
            @test vectors_near(again, value, 1e-13) && vectors_near(slopes, slope, 1e-12)
        end
    end
end

@testset "vectors: a part of a vector that a pass makes and changes" begin
    value, slope = prepare(gradient_kernel(VK.part_before_a_write; active = :q, want = :lp))([0.3, 0.4], [1.5, 0.5])
    @test value ≈ 10 * 2.5 * 0.25 && slope ≈ 20 * 2.5 .* [0.3, 0.4]
end

@testset "vectors: a list of indices that is written into, $name" for name in (:index_at_rest, :entry_of_a_computed_index)
    kernel = getfield(VK, name)
    ours, density = prepare(gradient_kernel(kernel; active = :q, want = :lp)), prepare(extract(kernel; want = :lp))
    for y in (Float64[], [1.5], [1.5, 0.5, -0.4])
        args = ([0.5, 0.8], y, [0.3, -0.7], [1, 1])[1:length(kernel.have_names)]
        value, slope = ours(args...)
        @test vectors_near(value, density(args...), 1e-13) && vectors_near(slope, vectors_central(density, args, 1), 1e-6)
    end
end

# In Julia both operands of `x .* (x .= v)` are the array as it is after the write.
@testset "vectors: an array that is an operand before it is written into" begin
    @testset "late write $k: $line" for (k, line) in enumerate((:(x .* (x .= q[1])), :([x; (x .= q[1])]), :((x, (x .= q[1]))[1]), :(x .* begin; x .= q[1]; x; end), :(identity(x) .* (x .= 1.0)),
            :(x .+= (x .= q[1])), :(let z = x; z; end .* (x .= 1.0)),
            # Julia computes the first operand of these last, with the sum.
            :((x .* 2) .+ (x .= q[1])), :(sin.(x .+ 1) .+ begin; x[1] = q[2]; x; end), :(((x .* 2) .+ 1) .+ begin; x[1] += 1.0; q; end),
            # A macro is written out before anything looks for a write.
            :(x .* @.(x = q[1])), :(@view(x[1:3]) .* (x .= q[1])),
            :((x, q)[1] .* (x .= q[1])), :((; a = x, b = (x .= q[1])).b), :((a = x, b = (x .= q[1])).a),
            # One argument writes what the other reads in the same call.
            :(sum(x; init = (x .= q[1]; 0.0))), :(sum((x .= q[1]; x); init = x[1])), :(sum(init = (x[1] = 7.0; 1.0), x)),
            :((t = 1.0; sum(x .* t; init = (t = 2.0; 1.0)))),
            # One array under two names, or in a tuple.
            :((z = x; (z .* 2) .+ begin; x[1] = 5.0; q; end)), :((p = (x, q); (p[1] .* 2) .+ begin; x[1] = 5.0; q; end)),
            :((p = (; a = x); (p.a .* 2) .+ begin; x[1] = 5.0; q; end)), :((z = x; sum(init = (x[1] = 7.0; 1.0), z))),
            # The write goes into an array of its own. Every array that an operand names counts as written into then.
            :(x .* sum(x; init = (y = q .* 2; y .= 1.0; y[1]))), :([1.0, 2.0, 0.5] .* sum(x; init = (y = q .* 2; y .= 1.0; y[1])))))
        kernel = Core.eval(VK, :(@kernel $(Symbol(:late_write_, k))(q::V) = begin; lp::Float64 = begin; x = q .* 2; sum($line); end; end))
        @test_throws "on a line of its own" gradient_kernel(kernel; active = :q, want = :lp)
    end
    # With the keyword first, @kernel saves its value before the fill or the product.
    # The sums are 2q[1] + length(q)*q[1] and 1 + 4sum(q).
    @testset "keyword first: $name" for (name, expected, slope) in (
            (:read_before_fill, 2.5, [5.0, 0.0, 0.0]), (:set_before_product, 6.0, [4.0, 4.0, 4.0]))
        kernel, q = getfield(VK, name), [0.5, -0.75, 1.5]
        @test prepare(extract(kernel; want = :lp))(q) == expected
        @test prepare(gradient_kernel(kernel; active = :q, want = :lp))(q) == (expected, slope)
    end
    for (k, line) in enumerate((:((x .= q[1]) .* x), :(sum(x .* 1.0) .+ (x .= q[1])), :(x[2] .* (x .= q[1])), :(x .+ begin; x[1] = q[2]; x; end),
            :(+(x .* 2, (x .= q[1]))), :(@. x = 2x + q[1]), :(@. x += q^2), :(@view(x[1:2]) .* q[2:3]),
            :((p = (q, 2.0); (p[1] .* p[2]) .+ begin; x[1] = 5.0; x; end)), :((z = x; (z[1] .* 2) .+ begin; x[1] = 5.0; q; end)),
            :((z = copy(x); (z .* 2) .+ begin; x[1] = 5.0; q; end)), :((; a = x[1], b = (x .= q[1])).b), :(sum([1.0, 2.0]; init = (y = q .* 2; y .= q[1]; y[2])) .* x)))
        kernel = Core.eval(VK, :(@kernel $(Symbol(:early_read_, k))(q::V) = begin; lp::Float64 = begin; x = q .* 2; sum(sin.($line)); end; end))
        q = [0.5, -0.8, 1.5]
        value, slope = Base.invokelatest(prepare(Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)), q)
        density = prepare(extract(kernel; want = :lp))
        @test value ≈ Base.invokelatest(density, q) && close_to(slope, Base.invokelatest(difference, density, (q,), 1); tolerance = 1e-8)
    end
end

@testset "vectors: what is refused, and why" begin
    message(kernel, active = :q) = try
        gradient_kernel(kernel; active, want = :lp)
        "nothing"
    catch e
        e isa GradientError ? sprint(showerror, e) : rethrow()
    end
    for kernel in (VK.two_names, VK.in_a_tuple, VK.through_a_view, VK.view_handed_on, VK.hidden_by_let, VK.one_after_the_loop,
            VK.one_without_a_pass, VK.seen_between_two, VK.named_between_two, VK.one_before_the_loop, VK.one_since_the_last_pass,
            VK.two_views, VK.part_of_a_tuple, VK.sum_of_a_list, VK.sum_of_a_tuple)
        @test occursin("another value may share", message(kernel))
    end
    for ((kernel, active), reason) in zip(NOT_TAKEN, ("a loop whose reverse needs a Matrix{Float64} from every pass", "writes into an array it is given",
            "a scan whose output is a vector with a length that is only known in its step"))
        @test occursin(reason, message(kernel, active))
    end
    @test occursin("hands on", message(VK.entry_of_carried))
    for kernel in (VK.index_written_later, VK.index_computed_then_written)
        @test occursin("needs a Vector{Float64} from every pass", message(kernel))
    end
    for kernel in (VK.made_and_filled, VK.copied_and_changed, VK.shows_a_work_array)
        @test occursin("hand on a copy", message(kernel))
    end
    @test occursin("anew in every pass", message(VK.in_a_loop))
    for kernel in (VK.grows, VK.grows_in_front, VK.grows_twice)
        @test occursin("the vector `x` gets longer", message(kernel))
    end
    @test occursin("gets longer", message(VK.grows_in_a_scan))
    # The slope is `[9, 0.5]`, and `[4.5, 0.5]` where the write is forgotten.
    @test prepare(extract(VK.part_after_a_write; want = :lp))([0.3, 0.4], [1.5, 0.5]) ≈ 2.9
    @test occursin("needs a Vector{Float64} from every pass", message(VK.part_after_a_write))
    # Whichever of the two finds it.
    @test try
        prepare(gradient_kernel(VK.longer_than_itself; active = :q, want = :lp))([0.3, 0.4], [1.5], [1.0, 2.0])
        false
    catch e
        e isa Union{GradientError,DimensionMismatch}
    end
    @test occursin("a write into `a`", message(VK.writes_into_the_start))
    for kernel in (VK.filled_by_a_function, VK.filled_by_a_recorded_function, VK.another_statements_array, VK.another_statements_part)
        @test occursin("writes into an array it is given", message(kernel))
    end
    # Refused as not known, or, where the steps of the function are asked, for the write itself.
    for kernel in (VK.filled_behind_a_step, VK.stored_behind_a_step)
        @test occursin(r"writes? into|another value may share|not known", message(kernel))
    end
end

# Each pass adds to its own layer of an array: `add_at!(view(out, :, :, k), …)`. `shifts_rows` is not
# among them, as the slope of its product calls BLAS, which `jax_source` does not print.
@testset "slopes of loops that carry a matrix, in JAX" begin
    kernels = (VK.scales_a_matrix, VK.moves_two, VK.turns_over, VK.scans_a_matrix)
    cases = Any[(k, active, args(3, 2)) for (k, active, args) in VECTORS if k in kernels]
    push!(cases, (VK.matrix_of_another_size, :q, ([0.5, 0.2], [1.0, 2.0, -0.4], [3.0 4.0; 0.5 1.5; -1.0 2.0])))
    @test length(cases) == 11
    wants = [(:lp, Symbol(active, :_bar)) for (_, active, _) in cases]
    gradients = [gradient_kernel(k; active) for (k, active, _) in cases]
    sources = [ReactiveKernels.jax_source(g; want) for (g, want) in zip(gradients, wants)]
    @test all(source -> !isempty(string(source)), sources)
    if rk_jax_available()
        there = rk_jax_evaluate_cases([(; src, args, grad = false, prepare = false) for (src, (_, _, args)) in zip(sources, cases)])
        @testset "case $i, `$active`" for (i, ((_, active, args), g, want, answer)) in enumerate(zip(cases, gradients, wants, there))
            lp, slope = prepare(g; want)(args...)
            @test answer.value[1] ≈ lp rtol = 1e-12
            @test answer.value[2] ≈ slope rtol = 1e-12
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
