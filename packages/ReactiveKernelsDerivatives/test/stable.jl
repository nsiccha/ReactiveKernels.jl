# Compositions that the core computes as one function: the slope keeps its digits where the value does.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, MutatingFunctions, Test
import ReactiveKernelsWGSL
using DifferentiationInterface: AutoEnzyme
import Enzyme

module Stable
using ReactiveKernels
using LinearAlgebra: I
using LogExpFunctions: logistic, logit, logsumexp
import SpecialFunctions
using ReactiveKernelsDistributionKernels.DistributionKernelSources: bernoulli, loggamma, _student_log1p, student_t
@kernel seen_or_not(q::Vector{Float64}, far::Vector{Float64}, seen::Vector{Bool}) = begin
    cells = plate(seen, far, q) do yi, e, a
        bernoulli(logistic(e + a)).logpdf(yi)
    end
    lp::Float64 = sum(cells)
end
# The core computes `loggamma(a + m) - loggamma(a)` as one function.
@kernel gamma_rise(q::Vector{Float64}, m::Vector{Int}) = begin lp::Float64 = sum(loggamma.(q .+ m) .- loggamma.(q)) end
@kernel gamma_fall(q::Vector{Float64}, m::Vector{Int}) = begin lp::Float64 = sum(loggamma.(q) .- loggamma.(m .+ q)) end
@kernel gamma_number(q::Vector{Float64}, m::Vector{Int}) = begin a = q[1]; k = m[1]; lp::Float64 = loggamma(a + k) - loggamma(a) end
@kernel gamma_in_cells(q::Vector{Float64}, m::Vector{Int}) = begin
    a = q[1]
    cells = plate(m) do k; loggamma(k + a) - loggamma(a); end
    lp::Float64 = sum(cells)
end
# Of a matrix, `exp(u)` is the matrix exponential, and the dotted division reads its entries.
@kernel by_matrix_exp(u::Matrix{Float64}, x::Matrix{Float64}) = begin lp::Float64 = sum(abs2, x ./ exp(u)) end
@kernel by_named_matrix_exp(u::Matrix{Float64}, x::Matrix{Float64}) = begin e = exp(u); lp::Float64 = sum(abs2, x ./ e) end
# A Student prior on many scales, with a gradient for its degrees of freedom, and with a
# place that is an input.
@kernel student_in_cells(q::Vector{Float64}, nu::Float64) = begin
    cells = plate(q) do x; _student_log1p(nu, exp(x)); end
    lp::Float64 = sum(cells)
end
@kernel student_moved(q::Vector{Float64}, c::Float64) = begin lp::Float64 = _student_log1p(3.0, (exp(q[1]) - c) / 2.5) end
@kernel student_scaled(q::Vector{Float64}) = begin lp::Float64 = _student_log1p(3.0, (exp(q[1]) - 0.0) / q[2]) end
@kernel student_law(q::Vector{Float64}) = begin lp::Float64 = student_t(3.0, 0.0, 2.5).logpdf(exp(q[1])) end
# Data of 32 bits, and all of 32 bits but for the 0, which makes the call one of 64.
@kernel student_by32(q::Vector{Float64}, s::Float32) = begin lp::Float64 = _student_log1p(3.0, (exp(q[1]) - 0.0) / s) end
@kernel student_all32(q::Vector{Float32}, s::Float32, nu::Float32) = begin lp::Float64 = _student_log1p(nu, (exp(q[1]) - 0.0) / s) end
@kernel student_nu32(q::Vector{Float64}, nu::Float32) = begin lp::Float64 = _student_log1p(nu, exp(q[1])) end
@kernel student_of_whole(k::Vector{Int}, nu::Float32) = begin lp::Float64 = sum(_student_log1p.(nu, exp.(k))) end
@kernel student_whole(k::Vector{Int}, q::Vector{Float32}, nu::Float32) = begin lp::Float64 = sum(_student_log1p.(nu, exp.(k .+ q))) end
# Here the shape is a value that the cells share, and may have none.
@kernel gamma_of_shared(q::Vector{Float64}, m::Vector{Int}) = begin
    cells = plate(m, q[1]) do k, r; a = 2 * r; loggamma(a + k) - loggamma(a); end
    lp::Float64 = sum(cells)
end
# One vector `loggamma.(a)` for several events.
@kernel gamma_of_events(q::Vector{Float64}, m::Matrix{Int}) = begin
    lg = loggamma.(q)
    lp::Float64 = begin
        total = 0.0
        for j in 1:size(m, 2), i in 1:length(q)
            total += loggamma(q[i] + m[i, j]) - lg[i]
        end
        total
    end
end
@kernel gamma_before_loop(q::Vector{Float64}, m::Vector{Int}) = begin
    a = q[1]
    lg = loggamma(a)
    lp::Float64 = begin; total = 0.0; for k in m; total += loggamma(a + k) - lg; end; total; end
end
@kernel gamma_by_count(q::Vector{Float64}, a::Vector{Float64}) = begin lp::Float64 = sum(loggamma.(a .+ q) .- loggamma.(a)) end
@kernel gamma_rise32(q::Vector{Float32}, m::Vector{Int}) = begin lp::Float32 = sum(SpecialFunctions.loggamma.(q .+ m) .- SpecialFunctions.loggamma.(q)) end
@kernel gamma_apart(q::Vector{Float64}, m::Vector{Int}) = begin lp::Float64 = sum(loggamma.(q .+ m) .- loggamma.(2 .* q)) end
@kernel scaled_residuals(q::Vector{Float64}, X::Matrix{Float64}, y::Vector{Float64}) = begin
    beta = q[1:end-1]
    log_sigma = q[end]
    r = (y .- X * beta) ./ exp(log_sigma)
    lp::Float64 = -sum(abs2, r) / 2 - length(y) * log_sigma - sum(abs2, beta) / 2
end
# `a` is a view that gets a slope of its own and others by index: the gradient adds the others into `of_kind.(a, …)`.
@kernel grouped_residuals(q::Vector{Float64}, group::Vector{Int}, y::Vector{Float64}) = begin
    a = view(q, 1:length(q)-1)
    log_sigma = q[end]
    r = a ./ exp(log_sigma)
    lp::Float64 = -sum(abs2, r) / 2 - length(a) * log_sigma - sum(abs2, y .- a[group]) / 2
end
@kernel grouped_scales(q::Vector{Float64}, group::Vector{Int}, y::Vector{Float64}) = begin
    a = view(q, 1:2)
    log_sigma = view(q, 3:4)
    r = a ./ exp.(log_sigma)
    lp::Float64 = -sum(abs2, r) / 2 - sum(log_sigma) - sum(abs2, y .- a[group]) / 2
end
const FORMS = [
    # Its name, the call of one number, the value, the slope, and where they are looked at.
    (:log1p_not, x -> :(log1p(-logistic($x))), x -> -log(1 + exp(x)), x -> -1 / (1 + exp(-x)), :far),
    (:log_not, x -> :(log(1 - logistic($x))), x -> -log(1 + exp(x)), x -> -1 / (1 + exp(-x)), :far),
    (:log_of, x -> :(log(logistic($x))), x -> -log(1 + exp(-x)), x -> 1 / (1 + exp(x)), :far),
    (:odds, x -> :(logit(logistic($x))), x -> x, x -> one(x), :far),
    (:log1p_not_exp, x -> :(log1p(-exp($x))), x -> log(1 - exp(x)), x -> 1 / (1 - exp(-x)), :below),
    (:log_not_exp, x -> :(log(1 - exp($x))), x -> log(1 - exp(x)), x -> 1 / (1 - exp(-x)), :below),
    (:log_exp, x -> :(log(exp($x))), x -> x, x -> one(x), :far),
    (:log1p_exp, x -> :(log1p(exp($x))), x -> log(1 + exp(x)), x -> 1 / (1 + exp(-x)), :far),
    (:log_exp_and_one, x -> :(log(exp($x) + 1)), x -> log(1 + exp(x)), x -> 1 / (1 + exp(-x)), :far),
    (:inv_exp, x -> :(inv(exp($x))), x -> exp(-x), x -> -exp(-x), :half),
    (:sqrt_exp, x -> :(sqrt(exp($x))), x -> exp(x / 2), x -> exp(x / 2) / 2, :far),
    (:power, x -> :(exp($x)^-2), x -> exp(-2x), x -> -2 * exp(-2x), :half),
    # A quotient by `exp(x)`, which goes to 0 or `Inf` long before the slope does.
    (:square_over_exp, x -> :((3 / exp($x))^2), x -> 9 * exp(-2x), x -> -18 * exp(-2x), :half),
    (:log_over_exp, x -> :(log(3 / exp($x))), x -> log(big(3)) - x, x -> -one(x), :most),
    (:over_unit_exp, x -> :(1.5f0 / (3 * exp($x))), x -> exp(-x) / 2, x -> -exp(-x) / 2, :most),
    (:inv_unit_exp, x -> :(inv(3 * exp($x))), x -> exp(-x) / 3, x -> -exp(-x) / 3, :most),
    # Computed as it is written, with a slope that has one exponential.
    (:twice_logistic, x -> :(2 * logistic($x)), x -> 2 / (1 + exp(-x)), x -> 2 * exp(-x) / (1 + exp(-x))^2, :far),
]
# The core's other forms: the call of one number, its value, and points at which the steps
# as they are written lose the value or the slope, among others.
sigmoid(x) = 1 / (1 + exp(-x))
const MORE_FORMS = [
    (:one_minus_logistic, x -> :(1 - logistic($x)), x -> sigmoid(-x), [40, 700, 0, -40, -700]),
    (:one_minus_exp, x -> :(1 - exp($x)), x -> 1 - exp(x), [1e-10, 1, -1e-10, -40, -700]),
    (:minus_one, x -> :(exp($x) - 1), x -> exp(x) - 1, [1e-10, 1, -1e-10, -40, 700]),
    (:log_odds, x -> :(log(logistic($x)) - log1p(-logistic($x))), x -> x, [40, 800, 0.5, -40, -800]),
    (:log_unit, x -> :(log(1.0 * exp($x))), x -> x, [800, 1, -800]),
    (:log_unit_logistic, x -> :(log(1.0 * logistic($x))), x -> log(sigmoid(x)), [800, 1, -800]),
    (:inv_unit, x -> :(inv(1.0 * exp($x))), x -> exp(-x), [300, 1, -300, 700]),
    (:over_unit, x -> :(3.0 / (1.0 * exp($x))), x -> 3 * exp(-x), [400, 1, -400]),
    (:half_power, x -> :(exp($x)^0.5), x -> exp(x / 2), [800, 1, -800]),
    (:exp_log_abs, x -> :(exp(log(abs($x)))), abs, [0.5, -3, 1e-300, 1e300]),
    (:exp_log_square, x -> :(exp(log(abs2($x)))), abs2, [0.5, -3, 1e-100]),
    (:exp_log_exp, x -> :(exp(log(exp($x)))), exp, [400, 1, -400]),
    (:log_two_exp, x -> :(log(exp($x) + exp(2 * $x))), x -> log(exp(x) + exp(2x)), [800, 1, -800]),
    # A Student prior on a scale, as such and divided by a scale of its own.
    (:student_of_exp, x -> :(_student_log1p(3.0, exp($x))), x -> log(1 + exp(2x) / 3), [712, 5000, 1, -40]),
    (:student_over, x -> :(_student_log1p(3.0, (exp($x) - 0.0) / 2.5)), x -> log(1 + exp(2x) / big(18.75)), [712, 5000, 1, -40]),
    # With dots the exponent is `exp.(.-x)`; `written_out_dotted` has `exp.(-x)`.
    (:sigmoid, x -> :(log(1 / (1 + exp(-$x)))), x -> log(sigmoid(x)), [800, 1, -30, -700]),
    (:sigmoid_complement, x -> :(log1p(-(1 / (1 + exp(-$x))))), x -> log(sigmoid(-x)), [800, 40, 34, 1, -30, -600]),
    (:sigmoid_of_plus, x -> :(log1p(-(1 / (1 + exp($x))))), x -> log(sigmoid(x)), [600, 1, -34, -40, -800]),
]
const POINTS = Dict((Float64, :far) => [5, 20, 34, 40, 700, 800, 0, -1, -40, -745, -800], (Float32, :far) => [5, 12, 16, 20, 80, 100, 0, -1, -40, -100],
    (Float64, :below) => [-1e-10, -1e-3, -1, -40, -745, -800], (Float32, :below) => [-1e-5, -1e-2, -1, -40, -100],
    (Float64, :half) => [5, 300, 0, -5, -300], (Float32, :half) => [5, 40, 0, -5, -40],
    (Float64, :most) => [5, 300, 400, 600, 0, -5, -300, -400, -600], (Float32, :most) => [5, 40, 60, 80, 0, -5, -40, -60, -80])
dots(x) = x
dots(x::Expr) = x.head === :call ? (Base.isoperator(x.args[1]) ? Expr(:call, Symbol(".", x.args[1]), map(dots, x.args[2:end])...) :
    Expr(:., x.args[1], Expr(:tuple, map(dots, x.args[2:end])...))) : x
# The outer call reads a name for what is inside it.
function named(x::Expr)
    if x.head === :.
        first_line, inside = named(x.args[2])
        return first_line, Expr(:., x.args[1], inside)
    end
    k = findfirst(a -> a isa Expr, x.args)
    y = copy(x.args); y[k] = :inner
    :(inner = $(x.args[k])), Expr(x.head, y...)
end
for (name, form, _, _) in MORE_FORMS
    @eval @kernel $(Symbol(name, :_number))(q::Vector{Float64}) = begin lp::Float64 = $(form(:(q[1]))) end
    @eval @kernel $(Symbol(name, :_dotted))(q::Vector{Float64}) = begin lp::Float64 = sum($(dots(form(:q)))) end
end
for T in (Float64, Float32)
    V, M = Vector{T}, Matrix{T}
    at(name, way) = Symbol(name, "_", way, T === Float64 ? "" : "32")
    for (name, form, _, _, _) in FORMS
        first_line, last_line = named(form(:(q[1])))
        dotted_first, dotted_last = named(dots(form(:q)))
        @eval begin
            @kernel $(at(name, :number))(q::$V) = begin lp::$T = $(form(:(q[1]))) end
            @kernel $(at(name, :number_named))(q::$V) = begin
                $first_line
                lp::$T = $last_line
            end
            @kernel $(at(name, :dotted))(q::$V) = begin lp::$T = sum($(dots(form(:q)))) end
            @kernel $(at(name, :dotted_named))(q::$V) = begin
                $dotted_first
                lp::$T = sum($dotted_last)
            end
        end
    end
    here(name) = Symbol(name, T === Float64 ? "" : "32")
    @eval begin
        # With data beside it: a yes-or-no observation, written with its probability.
        @kernel $(here(:observed))(q::$V, y::$V, far::$V) = begin
            p = logistic.(far .+ q)
            lp::$T = sum(y .* log.(p) .+ (1 .- y) .* log1p.(-p))
        end
        @kernel $(here(:grouped))(q::$V, far::$V, group::Vector{Int}) = begin
            p = logistic.(q)
            lp::$T = sum(log1p.(-p[group])) + sum(log1p.(-logistic.(q[group] .+ far)))
        end
        @kernel $(here(:whole_numbers))(q::$V, k::Vector{Int32}) = begin
            lp::$T = sum(log1p.(-logistic.(q .* k)))
        end
        # Where a branch, a loop and the cell of a plate make it.
        @kernel $(here(:in_arms))(q::$V, seen::Bool) = begin
            p = logistic(q[1])
            lp::$T = seen ? log(p) : log1p(-p)
        end
        @kernel $(here(:in_loop))(q::$V, far::$V) = begin
            lp::$T = begin
                total = zero($T)
                for i in 1:length(far)
                    p = logistic(q[1] + far[i])
                    total += log1p(-p) * q[2]
                end
                total
            end
        end
        # Here neither arm needs `p` itself.
        @kernel $(here(:in_loop_arms))(q::$V, far::$V, seen::Vector{Bool}) = begin
            lp::$T = begin
                total = zero($T)
                for i in 1:length(far)
                    p = logistic(q[1] + far[i])
                    total += seen[i] ? log(p) : log1p(-p)
                end
                total
            end
        end
        @kernel $(here(:in_cells))(q::$V, far::$V) = begin
            p = logistic.(q)
            cells = plate(p, q, far) do pi, qi, e
                log1p(-pi) + log1p(-logistic(qi + e))
            end
            lp::$T = sum(cells)
        end
        # Of several values.
        @kernel $(here(:two_exps))(q::$V, y::$V) = begin lp::$T = sum(log.(exp.(q) .+ exp.(2 .* q .+ y))) end
        @kernel $(here(:sum_of_exps))(q::$V, y::$V) = begin
            e = exp.(q .+ y)
            lp::$T = log(sum(e))
        end
        @kernel $(here(:logsumexp_named))(q::$V, y::$V) = begin lp::$T = logsumexp(q .+ y) end
        @kernel $(here(:difference))(q::$V) = begin
            p = logistic.(q)
            lp::$T = sum(log.(p) .- log1p.(-p))
        end
        # `1 / (1 + exp(-x))` is `logistic(x)`, written out.
        @kernel $(here(:written_out))(q::$V) = begin
            s = 1 / (1 + exp(-q[1]))
            lp::$T = log1p(-s) + 2 * log(1 / (1 + exp(-q[2])))
        end
        # The same with dots.
        @kernel $(here(:written_out_dotted))(q::$V) = begin
            lp::$T = sum(log1p.(-(1 ./ (1 .+ exp.(-q))))) + sum(log.(1 ./ (1 .+ exp.(-q))))
        end
        # The 1 has 64 bits, whatever `q` has.
        @kernel $(here(:wide_one))(q::$V) = begin lp = sum(log.(1.0 .- logistic.(q))) end
        # An array that is written to between the two calls, before the first, or not at all.
        @kernel $(here(:overwritten))(q::$V) = begin
            lp::$T = begin
                x = 2 .* q
                e = exp.(x)
                x[1] = 3
                sum(log1p.(e)) + x[2]
            end
        end
        @kernel $(here(:made_and_overwritten))(q::$V) = begin
            lp::$T = begin
                p = logistic.(q)
                p[1] = 0.5
                sum(log.(p))
            end
        end
        @kernel $(here(:overwritten_later))(q::$V) = begin
            lp::$T = begin
                x = 2 .* q
                e = exp.(x)
                total = zero($T)
                for i in 1:length(q)
                    total += sum(log1p.(e))
                    y = x
                    y[i] = 3
                end
                total
            end
        end
        @kernel $(here(:filled_before))(q::$V, far::$V) = begin
            lp::$T = begin
                x = zeros($T, length(far))
                for i in 1:length(far)
                    x[i] = far[i] + q[1]
                end
                sum(log1p.(-logistic.(x)))
            end
        end
        @kernel $(here(:there_and_back))(q::$V) = begin
            y = log.(exp.(q))
            lp::$T = sum(abs2, y) + sum(y)
        end
        @kernel $(here(:typed))(q::$V) = begin lp::$T = sum(q) + one(eltype(q)) end
        # A type whose name alone is another type, and one that is a union.
        @kernel $(here(:complex_type))(q::$V, z::Vector{ComplexF32}) = begin
            lp::$T = begin c = convert(eltype(z), 0.1); sum(q) * real(c) end
        end
        @kernel $(here(:complex_type_beside_write))(q::$V, z::Vector{ComplexF32}) = begin
            lp::$T = begin x = 2 .* q; x[1] = real(convert(eltype(z), 0.1)); sum(x) end
        end
        @kernel $(here(:union_type))(q::$V, z::Vector{Union{Float64,Int}}) = begin
            lp::$T = begin c = convert(eltype(z), 1); sum(q) * c end
        end
        # `y` is `x`, as another array.
        @kernel $(here(:second_written))(q::$V) = begin
            lp::$T = begin x = 2 .* q; y = log.(exp.(x)); y[1] = 3; sum(y) + x[1] end
        end
        @kernel $(here(:first_written))(q::$V) = begin
            lp::$T = begin x = 2 .* q; y = logit.(logistic.(x)); x[1] = 3; sum(y) + 0 * x[1] end
        end
        @kernel $(here(:input_as_it_is))(q::$V) = begin
            lp::$T = begin y = log.(exp.(q)); y[1] = 3; sum(y) end
        end
        # The array has a second name in the loop.
        @kernel $(here(:renamed_in_loop))(q::$V) = begin
            lp::$T = begin
                x = 2 .* q
                e = exp.(x)
                total = zero($T)
                for i in 1:length(q)
                    total += sum(log.(e))
                    y = identity(x)
                    y[i] = 3
                end
                total
            end
        end
        @kernel $(here(:typed_in_loop))(q::$V) = begin
            lp::$T = begin
                x = 2 .* q
                e = exp.(x)
                total = zero($T)
                for i in 1:length(q)
                    total += sum(log.(e))
                    y = x::$V
                    y[i] = 3
                end
                total
            end
        end
        # Other names for the same memory.
        @kernel $(here(:as_vector))(q::$V) = begin
            lp::$T = begin x = 2 .* q; e = exp.(x); y = vec(x); y[1] = 3; sum(log.(e)) end
        end
        @kernel $(here(:as_matrix))(q::$V) = begin
            lp::$T = begin x = 2 .* q; e = exp.(x); y = reshape(x, 1, 2); y[1, 1] = 3; sum(log.(e)) end
        end
        @kernel $(here(:beside_vector))(q::$V) = begin
            lp::$T = begin x = 2 .* q; y = vec(x); x[1] = 3; sum(y) end
        end
        @kernel $(here(:beside_matrix))(q::$V) = begin
            lp::$T = begin x = 2 .* q; y = reshape(x, 1, 2); x[1] = 3; sum(y) end
        end
        # A write that a call hides.
        @kernel $(here(:filled_between))(q::$V) = begin
            lp::$T = begin x = 2 .* q; e = exp.(x); fill!(x, 3); sum(log1p.(e)) end
        end
        # `x[index]` is filled once, before the loop: nothing overwrites it.
        @kernel $(here(:gathered_in_loop))(q::$V, x::$V, index::Vector{Int}) = begin
            lp::$T = begin
                total = zero($T)
                for t in eachindex(q)
                    total += sum(x[index]) * sqrt(q[t])
                end
                total
            end
        end
        @kernel $(here(:gathered_twice))(q::$V, x::$V, index::Vector{Int}) = begin
            lp::$T = begin
                total = zero($T)
                for t in eachindex(q)
                    r = q[t] .* x[index]
                    total += sum(r) + sum(abs2, r)
                end
                total
            end
        end
        # A sum of no entries is 0, whatever is written into the array after it.
        @kernel $(here(:summed_before))(q::$V, y::$V) = begin
            lp::$T = begin
                x = 2 .* y
                s = sum(x)
                for i in eachindex(x)
                    x[i] = 3
                end
                s * sqrt(q[1]) + sum(x)
            end
        end
        @kernel $(here(:unit_overwritten))(q::$V, A::$M) = begin
            lp::$T = begin
                S = q[1] .* Matrix(I, 2, 2)
                S[1, 2] = 5
                sum(abs2, A .+ S)
            end
        end
        # The function of a matrix, and those of its entries.
        @kernel $(here(:matrix_function))(q::$M) = begin lp::$T = sum(log.(exp(q))) end
        @kernel $(here(:matrix_entries))(q::$M) = begin lp::$T = log(sum(exp.(q))) + sum(log1p.(-logistic.(q))) end
        # Nothing for the core to take together.
        @kernel $(here(:as_written))(q::$V) = begin lp::$T = sum(sin.(logistic.(q))) + sum(log.(1 .+ q .* q)) end
    end
end
end

of(name, T) = getglobal(Stable, Symbol(name, T === Float64 ? "" : "32"))
slope_of(name, T; simplify = true) = prepare(gradient_kernel(of(name, T); active = :q); simplify)
exactly(f, T, x) = setprecision(() -> T(f(big(x))), BigFloat, 4000)
sigmoid(x) = 1 / (1 + exp(-x))
# Not `bytes`: runtests.jl loads all files into one `Main`, where that of roots.jl and shorter.jl takes the arguments as one tuple.
bytes_of_call(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); @allocated f(args...))

@testset "$name far out, $T" for (name, _, value, slope, where_) in Stable.FORMS, T in (Float64, Float32)
    points = T.(Stable.POINTS[T, where_])
    # As exact as the function of the last step: a few of its last digits, or the smallest numbers there are.
    close(x, y) = isapprox(x, y; rtol = 8eps(T), atol = 4 * nextfloat(zero(T)))
    # Prepared with `simplify = false`, the core computes the steps of the gradient as they
    # stand there: no slope may owe its digits to the core changing them once more.
    ways = [slope_of(string(name, "_", way), T; simplify) for simplify in (true, false) for way in (:number, :number_named, :dotted, :dotted_named)]
    for x in points, g in ways
        got, slopes = g(T[x])
        @test got isa T && slopes isa Vector{T}
        @test close(got, exactly(value, T, x)) && close(only(slopes), exactly(slope, T, x))
    end
    for g in ways[[3, 4, 7, 8]]
        @test close(sum(last(g(points)) .- exactly.(slope, T, points)), zero(T)) || last(g(points)) ≈ exactly.(slope, T, points)
        @test g(T[]) == (0, T[])
        @test isequal(g(T[NaN]), (T(NaN), T[NaN])) || name in (:odds, :log_exp, :log_over_exp)
    end
    fixed = prepare_nonallocating(gradient_kernel(of(string(name, "_dotted_named"), T); active = :q), points)
    @test bytes_of_call(fixed, points) == 0 && last(fixed(points)) == last(ways[4](points))
end

@testset "the value is the kernel's own, and Enzyme's slopes are the same, $T" for T in (Float64, Float32)
    far = T === Float64 ? T[33, 40, 700, -700, 2] : T[14, 40, 80, -80, 2]
    q, y = T[0.5, -0.25, 1, 0.125, -2], T[1, 0, 0, 1, 0]
    slopes = Dict(
        :observed => y .- sigmoid.(big.(far .+ q)),
        :in_cells => .-sigmoid.(big.(q)) .- sigmoid.(big.(q .+ far)))
    for (name, data) in ((:observed, (y, far)), (:in_cells, (far,)), (:grouped, (far[1:4], [2, 2, 5, 1])), (:two_exps, (far,)),
            (:sum_of_exps, (far,)), (:in_loop, (far,)), (:difference, ()), (:whole_numbers, (Int32[3, 40, 80, -80, 0],)), (:written_out, ()))
        kernel = of(name, T)
        value, got = slope_of(name, T)(q, data...)
        own = only(prepare(extract(kernel; want = (:lp,)))(q, data...))
        @test name === :difference ? value ≈ own : value === own
        @test got isa Vector{T}
        haskey(slopes, name) && @test got ≈ T.(slopes[name]) rtol = 8eps(T)
        there = slope_of(name, T; simplify = false)(q, data...)
        @test first(there) ≈ value && isapprox(last(there), got; rtol = 8eps(T))
        there = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, data...)
        @test isapprox(got, last(there); rtol = 100eps(T))
        fixed = prepare_nonallocating(gradient_kernel(kernel; active = :q), q, data...)
        @test bytes_of_call(fixed, q, data...) == 0 && last(fixed(q, data...)) ≈ got
    end
    for seen in (true, false), x in far
        value, got = slope_of(:in_arms, T)(T[x], seen)
        @test (value, got) == slope_of(:in_arms, T; simplify = false)(T[x], seen)
        @test only(got) ≈ T(seen ? sigmoid(-big(x)) : -sigmoid(big(x))) rtol = 8eps(T)
        @test value ≈ T(seen ? -log1p(exp(-big(x))) : -log1p(exp(big(x)))) rtol = 8eps(T)
    end
    for simplify in (true, false)
        far, seen = T === Float64 ? T[5, 34, 700, -800, -20] : T[5, 14, 80, -90, -12], Bool[0, 0, 1, 1, 0]
        value, slopes = slope_of(:in_loop_arms, T; simplify)(T[0], far, seen)
        p = sigmoid.(big.(far))
        @test value ≈ T(sum(ifelse.(seen, log.(p), log.(sigmoid.(-big.(far))))))
        @test slopes ≈ T[sum(seen .- p)]
    end
    # No row of data.
    @test slope_of(:observed, T)(T[], T[], T[]) == (0, T[]) && slope_of(:in_loop, T)(T[1, 2], T[]) == (0, [0, 0])
    @test slope_of(:grouped, T)(T[1, 2], T[], Int[]) == (0, [0, 0])
end

@testset "log(sum(exp.(x))) and logsumexp(x), $T" for T in (Float64, Float32)
    top = T === Float64 ? 800 : 100
    for name in (:sum_of_exps, :logsumexp_named), x in (T[top, top - 1, 0], T[-top, -top], T[3], T[0, 1, -1])
        value, slopes = slope_of(name, T)(x, zero(x))
        shares = exp.(big.(x)) ./ sum(exp.(big.(x)))
        @test value ≈ T(log(sum(exp.(big.(x))))) && slopes ≈ T.(shares)
        fixed = prepare_nonallocating(gradient_kernel(of(name, T); active = :q), x, zero(x))
        @test bytes_of_call(fixed, x, zero(x)) == 0
    end
    @test slope_of(:sum_of_exps, T)(T[], T[]) == (-Inf, T[])
end

# The gradient divides the residuals by `exp(s)` once more, after a write into its result
# (`add_at!(zero.(q), …)`), which writes nothing that the division reads. As it is written,
# the division is `0 / 0` at this scale.
@testset "a gradient that divides by a scale after a write into its result" begin
    X, beta = [1.0 0.0; 0.0 1.0; 1.0 1.0], [0.5, -1.0]
    for k in (prepare, prepare_nonallocating)
        value, slopes = k(gradient_kernel(Stable.scaled_residuals; active = :q))([beta; -800.0], X, X * beta)
        @test value ≈ 2400 - 1.25 / 2
        @test slopes ≈ [-0.5, 1.0, -3.0]
        gradient = gradient_kernel(Stable.grouped_residuals; active = :q)
        value, slopes = k(gradient)([0.0, 0.0, -800.0], [1, 2, 1], [1.0, 2.0, 3.0])
        @test value ≈ 1600 - 14 / 2
        @test slopes ≈ [4.0, 2.0, -2.0]
        gradient = gradient_kernel(Stable.grouped_scales; active = :q)
        value, slopes = k(gradient)([0.0, 0.0, -800.0, -800.0], [1, 2, 1], [1.0, 2.0, 3.0])
        @test value ≈ 1600 - 14 / 2
        @test slopes ≈ [4.0, 2.0, -1.0, -1.0]
    end
end

@testset "1 ./ (1 .+ exp.(-x)) keeps its digits, $T" for T in (Float64, Float32)
    for x in (T === Float64 ? T[5, 20, 34, 36, 40, 700, 800, -5, -40, -600] : T[5, 12, 15, 20, 80, 100, -5, -20, -80]), simplify in (true, false)
        value, slopes = slope_of(:written_out_dotted, T; simplify)(T[x])
        @test value ≈ T(-log1p(exp(big(x))) - log1p(exp(-big(x)))) rtol = 8eps(T)
        @test only(slopes) ≈ T(1 - 2 / (1 + exp(-big(x)))) rtol = 8eps(T)
    end
end

@testset "arrays that are written to, and matrices, $T" for T in (Float64, Float32)
    g(name, data...) = slope_of(name, T)(data...)
    q = T[0.5, -1]
    @test all(g(:overwritten, q) .≈ (T(sum(log1p.(exp.(2 .* big.(q)))) - 2), T.(2 .* sigmoid.(2 .* big.(q)) .+ [0, 2])))
    @test all(g(:made_and_overwritten, q) .≈ (T(log(big(0.5)) + log(sigmoid(big(q[2])))), T[0, sigmoid(-big(q[2]))]))
    @test all(g(:overwritten_later, q) .≈ (T(2 * sum(log1p.(exp.(2 .* big.(q))))), T.(4 .* sigmoid.(2 .* big.(q)))))
    far = T === Float64 ? T[5, 34, 700] : T[5, 14, 80]
    value, slopes = g(:filled_before, q, far)
    @test slopes ≈ T[-sum(sigmoid.(big.(far) .+ q[1])), 0] rtol = 8eps(T)
    @test value === only(prepare(of(:filled_before, T))(q, far))
    @test g(:second_written, q) == (2, [2, 2]) && g(:input_as_it_is, q) == (2, [0, 1])
    @test all(g(:first_written, q) .≈ (-1, [2, 2]))
    @test all(g(:renamed_in_loop, q) .≈ (-2, [4, 4])) && all(g(:typed_in_loop, q) .≈ (-2, [4, 4]))
    none = Int[]
    @test g(:gathered_in_loop, T[0], T[1, 2], none) == (0, [0]) && g(:gathered_in_loop, T[4], T[1, 2], [2, 2]) == (8, [1])
    @test g(:summed_before, T[0], T[]) == (0, [0]) && g(:summed_before, T[4], T[1, 3]) == (22, [2])
    @test g(:gathered_twice, T[2, 1], T[1, 3], [2, 1, 2]) == (7 * 3 + 19 * 5, [7 + 2 * 2 * 19, 7 + 2 * 19])
    fixed = prepare_nonallocating(gradient_kernel(of(:gathered_twice, T); active = :q), T[2, 1], T[1, 3], [2, 1, 2])
    @test bytes_of_call(fixed, T[2, 1], T[1, 3], [2, 1, 2]) == 0
    A = T[1 2; 3 4]
    @test g(:unit_overwritten, T[2], A) == (sum(abs2, A + [2 5; 0 2]), [2 * (3 + 6)])
    for name in (:as_vector, :as_matrix, :beside_vector, :beside_matrix, :filled_between, :matrix_function)
        @test_throws GradientError gradient_kernel(of(name, T); active = :q)
    end
    A = T[1 2; 3 maximum(far)]
    value, slopes = g(:matrix_entries, A)
    @test slopes isa Matrix{T} && isapprox(slopes, T.(exp.(big.(A)) ./ sum(exp.(big.(A))) .- sigmoid.(big.(A))); rtol = 8eps(T))
end

@testset "a division by a matrix exponential: $name" for name in (:by_matrix_exp, :by_named_matrix_exp)
    u, x = [0.1 0.2; 0.3 0.4], [1.0 2.0; 3.0 4.0]
    g = gradient_kernel(getglobal(Stable, name); active = :x)
    for prepared in (prepare(g), prepare_nonallocating(g))
        value, slopes = prepared(u, x)
        @test value ≈ sum(abs2, x ./ exp(u)) rtol = 1e-12
        @test slopes ≈ 2 .* x ./ exp(u) .^ 2 rtol = 1e-12
    end
end
@testset "a law of a probability close to 1, as the cell of a plate" begin
    q, far, seen = [0.1, -0.2, 0.3, 0.0, 0.5], [20.0, 34.0, 700.0, -34.0, 40.0], Bool[0, 0, 0, 1, 1]
    for simplify in (true, false)
        value, slopes = prepare(gradient_kernel(Stable.seen_or_not; active = :q); simplify)(q, far, seen)
        x = big.(far .+ q)
        @test value ≈ sum(ifelse.(seen, .-log1p.(exp.(-x)), .-log1p.(exp.(x))))
        @test all(isapprox.(slopes, ifelse.(seen, sigmoid.(-x), .-sigmoid.(x)); rtol = 1e-13))
    end
end

@testset "what else the core computes as one function: $name" for (name, _, exact, points) in Stable.MORE_FORMS
    for way in (:number, :dotted)
        kernel = getfield(Stable, Symbol(name, :_, way))
        g, plain = prepare(gradient_kernel(kernel; active = :q)), prepare(kernel)
        for x in Float64.(points)
            value, slopes = g([x])
            # In 4096 bits a difference has digits enough for a slope of 1e-304.
            truth, slope = setprecision(BigFloat, 4096) do
                h = big"1e-600" * max(abs(big(x)), big"1e-300")
                Float64(exact(big(x))), Float64((exact(big(x) + h) - exact(big(x) - h)) / 2h)
            end
            @test value ≈ truth rtol = 1e-13
            @test only(slopes) ≈ slope rtol = 1e-13
            @test value ≈ only(plain([x])) rtol = 1e-14
        end
    end
end

# At `a = 1e16` the slopes of the two terms are the same number.
rises(a, m) = sum((log(big(a) + j) for j in 0:m-1); init = big(0.0))
its_slope(a, m) = sum((1 / (big(a) + j) for j in 0:m-1); init = big(0.0))
@testset "a Student prior on a scale" begin
    @testset "in the cells of a plate, $active" for active in (:q, :nu)
        q, g = [712.0, 5000.0, 1.0, -40.0], gradient_kernel(Stable.student_in_cells; active)
        for nu in (3.0, 0.5, 1e6)
            value, slopes = prepare(g)(q, nu)
            t = exp.(2 .* big.(q)) ./ nu
            @test value ≈ sum(log1p.(t)) && value ≈ only(prepare(Stable.student_in_cells)(q, nu))
            @test slopes ≈ (active === :q ? 2 .* t ./ (1 .+ t) : -sum(t ./ (1 .+ t)) / nu) rtol = 1e-13
            # The same bits: the prepared gradient has no joined loop here, which could add up in another order.
            @test last(prepare_nonallocating(g, q, nu)(q, nu)) == slopes
        end
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, 3.0)])).value
        @test last(there) ≈ last(prepare(g)(q, 3.0))
        # No scale at all, one, and the errors of the kernel.
        @test first(prepare(g)(Float64[], 3.0)) == 0 && all(iszero, last(prepare(g)(Float64[], 3.0)))
        @test_throws DomainError prepare(g)(q, -1.0)
        @test first(prepare(g)(Float64[], -1.0)) == 0
    end
    # With a slope for the scale of the prior, of either sign, and as the law.
    g = prepare(gradient_kernel(Stable.student_scaled; active = :q))
    for (x, s) in ((712.0, 2.5), (712.0, -2.5), (1.0, 2.5), (1.0, -2.5))
        t = (exp(big(x)) / s)^2 / 3
        @test all(isapprox.(g([x, s]), (log1p(t), 2t / (1 + t) .* [1, -1 / s]); rtol = 1e-13))
    end
    # The kernel of the law gives `-Inf` at 712, where the density is finite.
    for x in (712.0, 1.0)
        value, slopes = prepare(gradient_kernel(Stable.student_law; active = :q))([x])
        t(x) = (exp(big(x)) / 2.5)^2 / 3
        @test value ≈ only(prepare(Stable.student_law)([1.0])) - 2 * (log1p(t(x)) - log1p(t(1))) rtol = 1e-13
        @test slopes ≈ [-4t(x) / (1 + t(x))] rtol = 1e-13
    end
    # The digits of 64 bits are kept beside data of 32.
    for (x, s) in ((1.0, 0.1f0), (-5.0, 1.0f-3), (712.0, 0.1f0))
        t = (exp(big(x)) / s)^2 / 3
        @test all(isapprox.(prepare(gradient_kernel(Stable.student_by32; active = :q))([x], s), (log1p(t), [2t / (1 + t)]); rtol = 1e-14))
    end
    for x in (1.0, -5.0, 712.0), nu in (3.0f0, 0.7f0)
        t = exp(2 * big(x)) / nu
        @test all(isapprox.(prepare(gradient_kernel(Stable.student_nu32; active = :q))([x], nu), (log1p(t), [2t / (1 + t)]); rtol = 1e-14))
    end
    for x in (1.0f0, -5.0f0, 100.0f0)
        t = (exp(big(x)) / 0.1f0)^2 / 3
        value, slopes = prepare(gradient_kernel(Stable.student_all32; active = :q))([x], 0.1f0, 3.0f0)
        # The kernel itself takes `log(nu)` in 32 bits.
        @test value ≈ log1p(t) rtol = 1e-14
        @test value ≈ only(prepare(Stable.student_all32)([x], 0.1f0, 3.0f0)) rtol = 1e-7
        @test slopes isa Vector{Float32} && slopes ≈ [2t / (1 + t)]
    end
    # The exponential of whole numbers is one of 64 bits.
    value, slope = prepare(gradient_kernel(Stable.student_of_whole; active = :nu))([1, 712], 3.0f0)
    t = exp.(2 .* big.([1, 712])) ./ 3
    @test value ≈ only(prepare(Stable.student_of_whole)([1, 712], 3.0f0)) rtol = 1e-7
    @test value ≈ sum(log1p.(t)) rtol = 1e-14
    @test slope isa Float32 && slope ≈ -sum(t ./ (1 .+ t)) / 3
    value, slopes = prepare(gradient_kernel(Stable.student_whole; active = :q))([1, 100], Float32[0.5, 0.5], 3.0f0)
    @test value ≈ only(prepare(Stable.student_whole)([1, 100], Float32[0.5, 0.5], 3.0f0)) && slopes isa Vector{Float32} && slopes[2] ≈ 2
    # An infinite number of degrees of freedom is the normal prior.
    g = prepare(gradient_kernel(Stable.student_in_cells; active = :q))
    @test all(g([1.0, -2.0], Inf) .≈ (exp(2.0) + exp(-4.0), [2 * exp(2.0), 2 * exp(-4.0)]))
    # Around a place other than 0 the call is taken as it is written.
    g = prepare(gradient_kernel(Stable.student_moved; active = :q))
    for c in (0.0, 1.5), x in (1.0, -40.0)
        z = (exp(big(x)) - c) / 2.5
        @test all(isapprox.(g([x], c), (log1p(z^2 / 3), [2z / (3 + z^2) * exp(big(x)) / 2.5]); rtol = 1e-13))
    end
end
@testset "loggamma(a + m) - loggamma(a), $name" for name in (:gamma_rise, :gamma_fall, :gamma_number)
    kernel, sign = of(name, Float64), name === :gamma_fall ? -1 : 1
    g = gradient_kernel(kernel; active = :q)
    for a in (0.5, 3.0, 300.0, 1e8, 1e12, 1e16), m in (0, 1, 3, 32, 40)
        for simplify in (true, false)
            value, slopes = prepare(g; simplify)([a], [m])
            @test isapprox(value, sign * rises(a, m); rtol = 1e-13, atol = 1e-13) && isapprox(only(slopes), sign * its_slope(a, m); rtol = 1e-12)
        end
        @test first(prepare(g)([a], [m])) ≈ only(prepare(kernel)([a], [m])) rtol = 1e-14
    end
    fixed = prepare_nonallocating(g, [1e12], [3])
    @test bytes_of_call(fixed, [1e12], [3]) == 0
    @test last(fixed([1e12], [3])) ≈ [sign * 3e-12] rtol = 1e-11
end
@testset "loggamma(a + m) - loggamma(a), where the cells of a plate share a" begin
    # `loggamma(a)` runs once, and the slope is the difference of two. The second takes `2q`.
    counts = [3, 40, 0]
    for (kernel, k) in ((Stable.gamma_in_cells, 1), (Stable.gamma_of_shared, 2))
        g = prepare(gradient_kernel(kernel; active = :q))
        for a in (0.5, 3.0, 200.0)
            value, slopes = g([a / k], counts)
            @test value ≈ sum(m -> rises(a, m), counts) rtol = 1e-13
            @test only(slopes) ≈ k * sum(m -> its_slope(a, m), counts) rtol = 1e-12
        end
        @test_broken only(last(g([1e12 / k], counts))) ≈ k * sum(m -> its_slope(1e12, m), counts) rtol = 1e-6
        @test g([0.5], Int[]) == (0.0, [0.0])
    end
end
@testset "loggamma(a + m) - loggamma(a), where loggamma(a) is made before a loop" begin
    g = gradient_kernel(Stable.gamma_before_loop; active = :q)
    @test !occursin("logrising", join([string(r.source) for r in g.graph.recipes]))
    @test last(prepare(g)([3.0], [3, 40, 0])) ≈ [its_slope(3, 3) + its_slope(3, 40)] rtol = 1e-12
    q, m = [0.5, 3.0], [3 40; 0 7]
    value, slopes = prepare(gradient_kernel(Stable.gamma_of_events; active = :q))(q, m)
    @test value ≈ sum(rises(q[i], m[i, j]) for i in 1:2, j in 1:2) rtol = 1e-13
    @test slopes ≈ [sum(its_slope(q[i], m[i, j]) for j in 1:2) for i in 1:2] rtol = 1e-12
end
@testset "loggamma(a + m) - loggamma(a), in the count, in 32 bits, and of two arguments" begin
    difference(f, x, h = big"1e-25") = (f(x + h) - f(x - h)) / 2h
    exactly = Stable.SpecialFunctions.loggamma       # also takes a `BigFloat`
    for a in (0.5, 3.0, 300.0, 1e8, 1e12), m in (0.25, 3.0, 31.5, 40.5)
        _, slopes = prepare(gradient_kernel(Stable.gamma_by_count; active = :q))([m], [a])
        @test only(slopes) ≈ difference(x -> exactly(a + x), big(m)) rtol = 1e-13
        _, slopes = prepare(gradient_kernel(Stable.gamma_by_count; active = :a))([m], [a])
        @test only(slopes) ≈ difference(x -> exactly(x + m) - exactly(x), big(a)) rtol = 1e-9
    end
    value, slopes = prepare(gradient_kernel(Stable.gamma_rise32; active = :q))(Float32[0.5, 7], [3, 2])
    @test value isa Float32 && slopes isa Vector{Float32} && slopes ≈ Float32[1 / 0.5 + 1 / 1.5 + 1 / 2.5, 1 / 7 + 1 / 8]
    # `loggamma(2a)` is another function: the two stay apart.
    _, slopes = prepare(gradient_kernel(Stable.gamma_apart; active = :q))([3.0], [2])
    @test only(slopes) ≈ difference(x -> exactly(x + 2) - exactly(2x), big(3.0)) rtol = 1e-13
    @test last(prepare(gradient_kernel(Stable.gamma_rise; active = :q))(Float64[], Int[])) == Float64[]
end

@testset "types, and what the core computes as it is written" begin
    for T in (Float64, Float32)
        @test slope_of(:typed, T)(T[1, 2]) == (4, [1, 1]) && slope_of(:there_and_back, T)(T[1, 800]) == (640802, [3, 1601])
    end
    # 0.1 in 32 bits.
    @test slope_of(:complex_type, Float64)([1.0, 2.0], ComplexF32[1]) == (3 * Float64(0.1f0), [0.1f0, 0.1f0])
    @test slope_of(:complex_type_beside_write, Float64)([1.0, 2.0], ComplexF32[1]) == (0.1f0 + 4.0, [0, 2])
    @test slope_of(:union_type, Float64)([1.0, 2.0], Union{Float64,Int}[1, 2.0]) == (3, [1, 1])
    value, slopes = slope_of(:wide_one, Float32)(Float32[40, 1])
    @test value isa Float64 && slopes isa Vector{Float32} && slopes ≈ Float32.(.-sigmoid.(big.([40, 1])))
    @test value === only(prepare(Stable.wide_one32)(Float32[40, 1]))
    text(name) = join((string(r.source) for r in gradient_kernel(of(name, Float64); active = :q).graph.recipes), "\n")
    @test occursin("logistic.(q)", text(:as_written)) && !occursin("logistic.(q)", replace(text(:log1p_not_dotted), "log1mlogistic" => ""))
    q = [0.3, -2.0]
    @test last(slope_of(:as_written, Float64)(q)) ≈ cos.(sigmoid.(q)) .* sigmoid.(q) .* sigmoid.(-q) .+ 2 .* q ./ (1 .+ q .* q)
end

@testset "in JavaScript: $name" for (name, data) in ((:observed, ([1.0, 0.0, 0.0], [33.0, 700.0, -700.0])), (:in_cells, ([33.0, 700.0, -700.0],)),
        (:sum_of_exps, ([800.0, 0.0, 799.0],)), (:two_exps, ([800.0, 0.0, 799.0],)), (:difference, ()), (:log1p_not_exp_dotted, ()), (:written_out, ()), (:there_and_back, ()),
        (:twice_logistic_dotted, ()), (:twice_logistic_number, ()))
    q = [-0.5, -40.0, -1.0]
    g = gradient_kernel(of(name, Float64); active = :q)
    value, slopes = prepare(g)(q, data...)
    there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, data...)])).value
    @test all(isfinite, slopes) && first(there) ≈ value && last(there) ≈ slopes
end

# A shader computes with 32 bits.
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "in WebGPU: $name" for (name, data) in ((:observed32, (; y = Float32[1, 0, 0], far = Float32[14, 40, -40])), (:log1p_not_dotted32, (;)), (:difference32, (;)), (:there_and_back32, (;)), (:twice_logistic_dotted32, (;)))
    q = Float32[0.5, -0.25, 1]
    g = gradient_kernel(getglobal(Stable, name); active = :q)
    source = wgsl_source(g, q, data...)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q, data...), 1)
        value, slopes = prepare(g)(q, data...)
        @test all(iszero, got["failures"])
        @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(got["q_bar"], slopes; rtol = 1e-4)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end
