using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# Affected Enzyme versions can lose the allocating arm of a broadcast in
# both modes (benchmark/repro_enzyme_new_or_filled_array.jl). Compare each
# result with a formula independent of the derivative being tested.
module NewArraysFixture
using ReactiveKernels, LinearAlgebra
const V = Vector{Float64}
@kernel poisson(u::V, x::V, y::V, c::Bool) = begin
    eta = u[1] .+ u[2] .* x
    rate = exp.(eta)
    total::Float64 = sum(y .* eta) - sum(rate)
end
@kernel by_a_product(u::V, x::V, y::V, c::Bool) = begin
    m = hcat(x, y) * u
    r = m .- y
    w = exp.(-abs.(r))
    total::Float64 = dot(w, r)
end
@kernel branch_of_data(u::V, x::V, y::V, c::Bool) = begin
    mu = if c
        u[1] .+ u[2] .* x
    else
        u[1] .* exp.(x .* u[2])
    end
    total::Float64 = sum(abs2, y .- mu)
end
@kernel cumulated(u::V, x::V, y::V, c::Bool) = begin
    mu = u[1] .+ u[2] .* x
    s = cumsum(mu)
    total::Float64 = sum(abs2, y .- s)
end
@kernel effects_twice(u::V, x::V, y::V, c::Bool) = begin
    w = exp.(u ./ 2)
    mu = w .* x
    total::Float64 = dot(mu, y) - sum(w)
end
@kernel in_two(u::V, x::V, y::V, c::Bool) = begin
    w = y .* u
    v = exp.(w ./ 9)
    total::Float64 = sum(v .* w)
end
@kernel two_arms(u::V, x::V, y::V, c::Bool) = begin
    w = if c
        y .* u
    else
        y .+ u
    end
    total::Float64 = sum(abs2, w)
end
@kernel logarithms(u::V, x::V, y::V, c::Bool) = begin
    a = u[1] .* x
    b = log.(a)
    total::Float64 = sum(b .* a)
end
end
const NA = NewArraysFixture
const NA_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const NA_ERROR = ReactiveKernels.NewArrayGradientError

# The value and the slopes in `u`, by hand.
na_by_mean(d, x) = [sum(d), sum(d .* x)]
function na_poisson(u, x, y, c)
    e = u[1] .+ u[2] .* x
    sum(y .* e) - sum(exp.(e)), na_by_mean(y .- exp.(e), x)
end
function na_product(u, x, y, c)
    r = x .* u[1] .+ y .* u[2] .- y
    w = exp.(-abs.(r))
    d = w .* (1 .- abs.(r))
    sum(w .* r), [sum(d .* x), sum(d .* y)]
end
function na_branch(u, x, y, c)
    if c
        r = y .- (u[1] .+ u[2] .* x)
        return sum(abs2, r), na_by_mean(-2 .* r, x)
    end
    e = exp.(x .* u[2])
    r = y .- u[1] .* e
    sum(abs2, r), [-2sum(r .* e), -2u[1] * sum(r .* x .* e)]
end
function na_cumulated(u, x, y, c)
    r = y .- cumsum(u[1] .+ u[2] .* x)
    sum(abs2, r), na_by_mean(reverse(cumsum(reverse(-2 .* r))), x)
end
function na_effects_twice(u, x, y, c)
    w = exp.(u ./ 2)
    sum(w .* x .* y) - sum(w), w ./ 2 .* (x .* y .- 1)
end
function na_in_two(u, x, y, c)
    w = y .* u
    v = exp.(w ./ 9)
    sum(v .* w), v .* (1 .+ w ./ 9) .* y
end
na_two_arms(u, x, y, c) = c ? (sum(abs2, y .* u), 2 .* y .^ 2 .* u) : (sum(abs2, y .+ u), 2 .* (y .+ u))
function na_logarithms(u, x, y, c)
    a = u[1] .* x
    sum(log.(a) .* a), [sum(x .* (log.(a) .+ 1)), 0.0]
end

na_data(n) = [0.2 + cos(i) / 3 for i in 1:n], [0.25 + sin(i) / 9 for i in 1:n]
na_two(n; c = true) = ([0.4, -0.3], na_data(n)..., c)
na_long(n; c = true) = ([0.5 + i / n for i in 1:n], na_data(n)..., c)
na_log_args(sign) = ([0.4 * sign, -0.3], [0.6 + cos(i) / 3 for i in 1:4], last(na_data(4)), true)
# kernel, by hand, the arguments of the preparation, those of the call, the stored and the needed size
const NA_CALLS = (
    ("another length, longer: a rate", NA.poisson, na_poisson, na_two(4), na_two(6), (4,), (6,)),
    ("another length, shorter: a rate", NA.poisson, na_poisson, na_two(4), na_two(3), (4,), (3,)),
    ("prepared without rows: a rate", NA.poisson, na_poisson, na_two(0), na_two(3), (0,), (3,)),
    ("longer: a matrix product", NA.by_a_product, na_product, na_two(4), na_two(6), (4,), (6,)),
    ("shorter: a matrix product", NA.by_a_product, na_product, na_two(4), na_two(3), (4,), (3,)),
    ("longer: a conditional mean", NA.branch_of_data, na_branch, na_two(4), na_two(6), (4,), (6,)),
    ("shorter: a conditional mean", NA.branch_of_data, na_branch, na_two(4), na_two(3), (4,), (3,)),
    ("switch to an exponential mean", NA.branch_of_data, na_branch, na_two(4), na_two(4; c = false), (0,), (4,)),
    ("switch to a linear mean", NA.branch_of_data, na_branch, na_two(4; c = false), na_two(4), (0,), (4,)),
    ("another length, longer: a cumulated sum", NA.cumulated, na_cumulated, na_two(4), na_two(6), (4,), (6,)),
    ("another length, shorter: a cumulated sum", NA.cumulated, na_cumulated, na_two(4), na_two(3), (4,), (3,)),
    ("another length, longer: effects", NA.effects_twice, na_effects_twice, na_long(4), na_long(6), (4,), (6,)),
    ("another length, shorter: effects", NA.effects_twice, na_effects_twice, na_long(4), na_long(3), (4,), (3,)),
    ("another length, longer: two steps", NA.in_two, na_in_two, na_long(4), na_long(6), (4,), (6,)),
    # Even with bounds checks enabled the value included the fourth term
    # from preparation, while all three derivatives were correct.
    ("another length, shorter: two steps", NA.in_two, na_in_two, na_long(4), na_long(3), (4,), (3,)),
    ("same arm, shorter: one step", NA.two_arms, na_two_arms, na_long(4), na_long(3), (4,), (3,)),
    ("same arm, longer: one step", NA.two_arms, na_two_arms, na_long(4), na_long(6), (4,), (6,)),
    ("the other arm at the same length", NA.two_arms, na_two_arms, na_long(4), na_long(4; c = false), (0,), (4,)),
    ("the first arm at the same length", NA.two_arms, na_two_arms, na_long(4; c = false), na_long(4), (0,), (4,)),
    ("prepared where the kernel throws", NA.logarithms, na_logarithms, na_log_args(-1), na_log_args(1), (0,), (4,)))

na_prepared(kernel, from) = prepare_ad(prepare_nonallocating(prepare(kernel; want = :total), from...),
    NA_BACKEND, from...; active = :u, type_stability_level = :rk)
function na_right(ad, by_hand, args)
    g = fill(NaN, length(first(args)))
    value, = ad_value_and_gradient!(ad, g, args...)
    expected, slopes = by_hand(args...)
    @test value ≈ expected
    @test axes(g) == axes(slopes)
    @test all(isapprox.(g, slopes))
end

println("NEW ARRAYS on Julia $VERSION, Enzyme $(pkgversion(Enzyme)), library ",
        isdefined(Enzyme, :dogfood_libenzyme) ? Enzyme.dogfood_libenzyme() : Enzyme.Compiler.Enzyme_jll.libEnzyme_path,
        ": repair reported $NEW_ARRAY_REPAIRED, calls stop by name $NEW_ARRAY_REFUSED")
@testset "the derivative stops only where Julia is 1.12 and the repair is not reported" begin
    @test ReactiveKernels._AD_NEW_ARRAY_LOST[] == NEW_ARRAY_REFUSED
end

# The same lazy broadcast in an ordinary call and in each derivative.
# An empty slot and a short slot both need a new array. The filled one
# gives a positive control for the value and the directional derivative.
na_scaled(b, r, slot) =
    sum(ReactiveKernels._ad_na_materialize_loop!(slot, Base.broadcasted(*, b[1], r)))
function na_forward(b, r, slot)
    Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(na_scaled),
        Enzyme.Duplicated(b, [1.0, 0.0, 0.0]), Enzyme.Const(r),
        Enzyme.Duplicated(slot, typeof(slot)(zero(slot[]))))
end
function na_reverse(b, r, slot)
    db = zero(b)
    _, v = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(na_scaled),
        Enzyme.Active, Enzyme.Duplicated(b, db), Enzyme.Const(r),
        Enzyme.Duplicated(slot, typeof(slot)(zero(slot[]))))
    db[1], v
end
@testset "forward and reverse derivatives of a broadcast with a stored array" begin
    b, r = [1.5, 2.0, -1.0], [0.5 + i / 3 for i in 1:3]
    for n in (3, 0, 2)
        slot = Ref(zeros(n))
        @test na_scaled(b, r, slot) ≈ 5.25
        @test length(slot[]) == n
        for derivative in (na_forward, na_reverse)
            if n == 3 || NEW_ARRAY_REPAIRED
                d, v = derivative(b, r, Ref(zeros(n)))
                @test v ≈ 5.25
                @test d ≈ 3.5
            elseif NEW_ARRAY_REFUSED
                check_new_array_refusal(() -> derivative(b, r, Ref(zeros(n))), (n,), (3,))
            end
        end
    end
    # Equal axes do not suffice when the element type differs.
    narrow = Ref(zeros(Float32, 3))
    @test na_scaled(b, r, narrow) ≈ 5.25
    @test iszero(narrow[])
end

@testset "prepared pushforward and pullback after a length change" begin
    from, to = na_two(4), na_two(6)
    k = prepare_nonallocating(prepare(NA.poisson; want = :total), from...)
    v = ([1.0, -0.6],)
    push = prepare_ad_pushforward(k, AutoEnzyme(; mode = Enzyme.Forward), v, from...; active = :u)
    pull = prepare_ad_pullback(k, NA_BACKEND, 2.0, from...; active = :u)
    for args in (from, to, to, from)
        value, g = na_poisson(args...)
        @test k(args...) ≈ value
        if args === to && NEW_ARRAY_REFUSED
            check_new_array_refusal(() -> ad_pushforward(push, v, args...), (4,), (6,))
            check_new_array_refusal(() -> ad_pullback(pull, 2.0, args...), (4,), (6,))
        elseif args === from || NEW_ARRAY_REPAIRED
            @test only(ad_pushforward(push, v, args...)) ≈ sum(g .* only(v))
            @test ad_pullback(pull, 2.0, args...) ≈ 2 .* g
        end
    end
end

@testset "a prepared gradient that needs a new array: $name" for (name, kernel, by_hand, from, to, stored, needed) in NA_CALLS
    original = deepcopy((from, to))
    throwing = kernel === NA.logarithms
    ad = if throwing && NEW_ARRAY_REFUSED
        @test_logs (:warn, r"NewArrayGradientError") match_mode = :any na_prepared(kernel, from)
    else
        na_prepared(kernel, from)
    end
    if NEW_ARRAY_REFUSED
        for _ in 1:2
            check_new_array_refusal(() -> ad_value_and_gradient!(ad, zero(first(to)), to...), stored, needed)
        end
        @test_throws NA_ERROR ad_value_and_gradient(ad, to...)
        @test_throws NA_ERROR ad_gradient(ad, to...)
        throwing || na_right(ad, by_hand, from)
        na_right(na_prepared(kernel, to), by_hand, to)
    elseif NEW_ARRAY_REPAIRED
        for args in (to, to, from, to)
            throwing && args === from && continue
            na_right(ad, by_hand, args)
        end
    elseif !throwing
        na_right(ad, by_hand, from)
    end
    ordinary = prepare_ad(prepare(kernel; want = :total), NA_BACKEND, from...; active = :u, type_stability_level = :rk)
    na_right(ordinary, by_hand, to)
    if NEW_ARRAY_REFUSED || NEW_ARRAY_REPAIRED
        k = prepare_nonallocating(prepare(kernel; want = :total), from...)
        check_new_array_pushforward(k, :u, from, to, by_hand(to...), stored, needed)
    end
    @test (from, to) == original
end

@testset "the message is true for its case" begin
    for (stored, needed, reason) in ((nothing, (), :absent), ((4,), (6,), :axes),
            ((0,), (3,), :axes), ((3,), (3,), :eltype),
            ((4,), (3,), :axes), ((3,), (3,), :whole), ((2, 2), (2, 2), :shared))
        message = sprint(showerror, NA_ERROR(stored, needed, reason))
        @test occursin("`noinline_replaced_calls`", message)
        @test occursin("a new array of size $needed", message)
        @test occursin("no stored array", message) == (reason === :absent)
        if stored !== nothing
            @test occursin("stored array has size $stored", message)
        end
        @test occursin("axes differ", message) == (reason === :axes)
        @test occursin("different element type", message) == (reason === :eltype)
        @test occursin("as a whole", message) == (reason === :whole)
        @test occursin("shares", message) == (reason === :shared)
        if reason !== :axes
            @test !occursin("prepare", lowercase(message))
        end
    end
end
