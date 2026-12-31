# A loop in a loop that does not show in the source: a function with a loop, or a call
# that gives a tuple for every entry, inside a `for` (`check` of `plates.jl`).

module HiddenLoops
using ReactiveKernels
using ReactiveKernels: _rk_logrising as logrising
const V, M = Vector{Float64}, Matrix{Float64}

ReactiveKernels.@traceable function inner(q, yi)
    s = 0.0
    for j in eachindex(q)
        s += q[j] * yi
    end
    s
end
@kernel helper_in_loop(q::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += inner(q, y[i])
        end
        t * q[1]
    end
end
@kernel helper_total_last(q::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += inner(q, y[i])
        end
        t
    end
end
@kernel helper_factor_before(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        t = 0.0
        for i in eachindex(y)
            t += inner(q, y[i])
        end
        t * a
    end
end
ReactiveKernels.@traceable function poly(a, c, yi)
    s = 0.0
    for j in 1:3
        s += a * yi^j + c
    end
    s
end
@kernel helper_numbers(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        t = 0.0
        for i in eachindex(y)
            t += poly(a, c, y[i])
        end
        t * q[3]
    end
end
@kernel helper_numbers_before(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        f = q[3]
        t = 0.0
        for i in eachindex(y)
            t += poly(a, c, y[i])
        end
        t * f
    end
end
both(x) = (sc = sincos(x); sc[1] * sc[2])
@kernel tuple_in_a_pass(q::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += sum(both.(q .* y[i]))
        end
        t
    end
end
@kernel tuple_in_a_pass_scaled(q::V, y::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += sum(both.(q .* y[i]))
        end
        t * q[1]
    end
end
ReactiveKernels.@traceable function weighted(x, q, j)
    s = 0.0
    for i in eachindex(q)
        s += x[i, j] * q[i]^2
    end
    s
end
@kernel helper_scaled(q::V, x::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        total = 0.0
        for j in axes(x, 2)
            total += weighted(x, q, j)
        end
        total * q[1]
    end
end
@kernel helper_through_exp(q::V, x::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        total = 0.0
        for j in axes(x, 2)
            total += weighted(x, q, j)
        end
        exp(total / 4)
    end
end
@kernel helper_not_scaled(q::V, x::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        total = 0.0
        for j in axes(x, 2)
            total += weighted(x, q, j)
        end
        total
    end
end
@kernel rule_scaled(q::V, x::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        total = 0.0
        for j in axes(x, 2)
            total += sum(logrising.(1 .+ q .^ 2 .* x[1, j]^2, k))
        end
        total * q[1]
    end
end
@kernel rule_through_exp(q::V, x::M, k::Vector{Int}) = begin
    lp::Float64 = begin
        total = 0.0
        for j in axes(x, 2)
            total += sum(logrising.(1 .+ q .^ 2 .* x[1, j]^2, k))
        end
        exp(total / 4)
    end
end
# From review.ad-loops and ad-loops: the called loop beside an array, in a value that is
# carried, in one that is written, two loops deep and in an arm of a branch.
@kernel array_from_elsewhere(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        t = 0.0
        for i in eachindex(y)
            t += poly(a, c, y[i]) + q[i] * y[i]
        end
        t * a
    end
end
@kernel carried_unread(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        t = 0.0
        x = 0.0
        for i in eachindex(y)
            x = 0.5 * x + poly(a, c, y[i])
            t += x * x
        end
        t
    end
end
@kernel written_array(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        z = zeros(length(y))
        t = 0.0
        for i in eachindex(y)
            z[i] = poly(a, c, y[i])
            t += z[i] * z[i]
        end
        t
    end
end
@kernel one_attempt_back(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        c = q[2]
        t = 0.0
        x = 0.0
        for i in eachindex(y)
            x = 0.5 * x + poly(a, c, y[i])
            t += x * x
        end
        t + x
    end
end
@kernel two_levels(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        t = 0.0
        for i in eachindex(y)
            s = 0.0
            for k in eachindex(y)
                s += inner(q, y[k])
            end
            t += s * y[i]
        end
        t * a
    end
end
@kernel in_an_arm(q::V, y::V) = begin
    lp::Float64 = begin
        a = q[1]
        t = 0.0
        for i in eachindex(y)
            t += y[i] > 0 ? inner(q, y[i]) : q[i]
        end
        t * a
    end
end
# A plate without an array has a single cell. Refused as in every plate, and not wrong:
# nobody has compared the shape there yet.
@kernel in_the_only_cell(q::V, y::V, c::Float64) = begin
    cell = plate(c) do ci
        s = begin
            t = 0.0
            for i in eachindex(y)
                t += inner(q, y[i])
            end
            t * ci
        end
        s
    end
    lp::Float64 = sum(cell)
end
# Tuples for every entry, of data alone: no gradient flows through them.
ReactiveKernels.@traceable waves(x, y) = (sc = sincos(y); sc[1] * x + sc[2] * x^2)
@kernel tuples_of_data(q::V, y::V, w::V) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(w)
            t += sum(waves.(q[1], y .* w[i])) * q[2]
        end
        t
    end
end
end # module

# Up to core 0.2.346 `prepare_nonallocating` threw ("deepcopy of Modules") for the gradients of
# the kernels here that call `poly`: it could not copy the power `yi^j`, whose exponent is a
# variable. Unlike `check`, this one goes on where the Enzyme of the run refuses a kernel.
isdefined(@__MODULE__, :difference) || include("differences.jl")
same_as_enzyme(kernel, q, y; name, active = :q) = @testset "$name" begin
    slope = gradient_kernel(kernel; active, want = :lp)
    value, slopes = prepare(slope)(q, y)
    density = prepare(extract(kernel; want = :lp))
    @test isapprox(value, density(q, y); atol = 1e-13) && size(slopes) == size(active === :q ? q : y)
    reusing = prepare_nonallocating(slope)
    @test isequal(reusing(q, y), (value, slopes))
    @test allocated(reusing, (q, y)) == 0
    true_ones = difference((a...) -> density(a...), (q, y), active === :q ? 1 : 2)
    @test close_to(slopes, true_ones; tolerance = 1e-8)
    theirs = ask_enzyme(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp), q, y)
    theirs === nothing || like_enzyme((slopes,), (last(theirs),), (true_ones,); tolerance = 1e-12, known = 1e-8)
end

@testset "a loop in a function that a loop calls" begin
    H, y, x, k = HiddenLoops, [0.5, 2.5, -1.0], [0.3 -0.4; 0.7 0.2; -0.1 0.5], [2, 1, 3]
    check(H.helper_total_last, [0.3, -0.2], y; name = "a called loop, the total is the result")
    check(H.helper_not_scaled, [0.8, -0.5, 1.2], x, k; name = "a called loop over a column")
    for kernel in (:helper_numbers, :helper_numbers_before)
        same_as_enzyme(getglobal(H, kernel), [0.3, -0.2, 0.7], y; name = "a called loop that reads numbers: $kernel")
    end
    check(H.tuples_of_data, [0.3, -0.2], [0.4, 1.1], y; name = "tuples of data in a loop", js = false)
    @test_throws "a loop in the cell of a plate" gradient(H.in_the_only_cell)
    # Once the part of the called loop came in twice: its reverse was written two times.
    check(H.helper_factor_before, [0.3, -0.2], y; name = "a called loop, and a factor read before the loop")
    @test last(prepare(gradient(H.helper_factor_before))([0.3, -0.2], y)) ≈ [0.8, 0.6]
    for kernel in (:helper_factor_before, :array_from_elsewhere, :carried_unread, :written_array, :one_attempt_back,
            :two_levels, :in_an_arm), active in (:q, :y)
        # Two loops around the called one would keep an array of every pass.
        kernel === :two_levels && active === :q && continue
        same_as_enzyme(getglobal(H, kernel), [0.3, -0.2, 0.7], [0.5, 1.5, -0.8]; name = "$kernel in $active", active)
        same_as_enzyme(getglobal(H, kernel), [0.3, -0.2], Float64[]; name = "$kernel in $active, no pass", active)
    end
    # `sincos` calls `evalpoly` in a way that Julia gives no type for.
    for (reason, kernels) in ("needs a Vector{Float64} from every pass" => (:two_levels, :helper_in_loop, :helper_scaled, :helper_through_exp,
                :rule_scaled, :rule_through_exp),
            "in `sincos`" => (:tuple_in_a_pass, :tuple_in_a_pass_scaled)), kernel in kernels
        @test_throws reason gradient(getglobal(H, kernel))
    end
end
