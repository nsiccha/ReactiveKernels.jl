module SharedSoftplusTests
using Test, ReactiveKernels, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
import DifferentiationInterface
using LogExpFunctions: log1pexp, logistic, loglogistic, log1mlogistic
using LinearAlgebra: dot
using InteractiveUtils: code_llvm
import Enzyme

@kernel softplus_total(x::Vector{Float64}, seed::Float64) = begin
    cells = plate(x) do xi
        rk_log1pexp(xi)
    end
    total::Float64 = seed * sum(cells)
    return total
end

@kernel softplus_of(x) = begin
    y = rk_log1pexp(x)
    return y
end

@testset "shared stable softplus value and partial" begin
    f = rk_log1pexp
    setprecision(BigFloat, 512) do
        for x in (-1000.0,-745.0,-700.0,-40.0,-20.0,-1.0,-eps(),-0.0,
                0.0,eps(),1.0,20.0,40.0,700.0,1000.0)
            ref = Float64(log1p(exp(BigFloat(x))))
            dref = Float64(inv(1+exp(-BigFloat(x))))
            v,d = derivative_cut(f,(true,),x)
            @test v ≈ ref rtol=2eps(Float64)
            @test d ≈ dref rtol=2eps(Float64)
            @test f(x) == v
            for seed in (-1.3,0.0,1.0)
                wrapped = z -> seed*f(z)
                dr = Enzyme.autodiff(Enzyme.Reverse,wrapped,Enzyme.Active(x))[1][1]
                df = Enzyme.autodiff(Enzyme.Forward,f,Enzyme.Duplicated(x,seed))[1]
                @test dr ≈ seed*dref rtol=4eps(Float64)
                @test df ≈ seed*dref rtol=4eps(Float64)
            end
        end
    end
    @test derivative_cut(f,(true,),-Inf)==(0.0,0.0)
    @test derivative_cut(f,(true,),Inf)==(Inf,1.0)
    @test all(isnan,derivative_cut(f,(true,),NaN))
    @test isnan(f(NaN)) && f(Inf)==Inf && f(-Inf)==0.0

    # The primal call plans the one value-only recipe, whose tail shortcuts
    # (`x` above 34, `exp(x)` below -37) return the joint recipe's bits.
    @test count(step -> step[1] !== nothing && step[2] isa Integer,
        typeof(f).parameters[4][2]) == 1
    @test f(40.0)===40.0 && f(-40.0)===exp(-40.0)
    for x in Float32[-2, -0.5, 0.5, 2]
        @test f(x) === max(x, 0.0) + log1p(exp(-abs(x)))
    end
    for x in (34.0,prevfloat(34.0),nextfloat(34.0),-37.0,prevfloat(-37.0),
            nextfloat(-37.0),prevfloat(-1.0),-1.0,nextfloat(-1.0),
            prevfloat(1.0),1.0,nextfloat(1.0),-745.2,-746.0,1e300,-1e300,
            range(-800.0,800.0;length=40_001)...)
        @test f(x)===derivative_cut(f,(true,),x)[1]
    end

    backend=AutoEnzyme(;mode=Enzyme.Reverse)
    for nonallocating in (false,true), enabled in (false,true)
        x0=[-.2,.3,40.0]
        op=with_plate_reverse(enabled) do
            k=nonallocating ? prepare_nonallocating(softplus_total,x0,1.0) : prepare(softplus_total)
            prepare_ad(k,backend,x0,1.0;active=:x)
        end
        for n in (0,3,257), seed in (-1.3,0.0,1.0)
            x=[sin(i)*100 for i in 1:n]
            saved=copy(x)
            g=fill(99.0,n)
            value,gradient=ad_value_and_gradient!(op,g,x,seed)
            @test value ≈ seed*sum(log1pexp,x;init=0.0)
            @test gradient ≈ seed.*logistic.(x)
            @test gradient === g
            @test x == saved
        end
    end
end

@testset "a Float32 argument has a Float32 cotangent of the Float64 partial" begin
    # The result and partial are declared Float64 for every real input. In
    # reverse mode the cotangent of an active Float32 argument is that partial
    # in Float32; a forward tangent has the Float64 result's type.
    f = rk_log1pexp
    soft = prepare(softplus_of)
    reverse_backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for x in Float32[-40, -2, -0.5, 0, 0.3, 2, 40]
        value, partial = derivative_cut(f, (true,), x)
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f),
            Enzyme.Active, Enzyme.Active(x))
        @test reverse[2] === value
        @test reverse[1][1] === Float32(partial)
        forward = Enzyme.autodiff(Enzyme.Forward, Enzyme.Const(f),
            Enzyme.Duplicated, Enzyme.Duplicated(x, 1f0))
        @test only(forward) === partial
        # Through a prepared kernel and DifferentiationInterface.
        d = DifferentiationInterface.derivative(soft, reverse_backend, x)
        @test d isa Float32
        @test d == Float32(partial)
    end
end

# Exercise the owned value recipe itself: differentiating rk_log1pexp uses
# its generated joint adapter and would conceal a nonsmooth primal at zero.
@testset "ordinary differentiation of the softplus value recipe" begin
    f = ReactiveKernels._rk_log1pexp_value
    for x in (-Inf, -1000.0, -745.0, prevfloat(-37.0), -37.0,
            nextfloat(-37.0), prevfloat(-1.0), -1.0, nextfloat(-1.0),
            -eps(), prevfloat(0.0), -0.0, 0.0, nextfloat(0.0), eps(),
            prevfloat(1.0), 1.0, nextfloat(1.0), prevfloat(34.0), 34.0,
            nextfloat(34.0), 1000.0, Inf)
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f),
                                  Enzyme.Active, Enzyme.Active(x))
        dref = setprecision(BigFloat, 512) do
            Float64(inv(1 + exp(-BigFloat(x))))
        end
        @test reverse[2] === rk_log1pexp(x)
        @test reverse[1][1] ≈ dref rtol = 8eps(Float64)
        if iszero(x)
            @test reverse[1][1] === 0.5
        end
    end
    jacobian(x) = -f(-x) - f(x)
    for x in (-1.0, -eps(), -0.0, 0.0, eps(), 1.0)
        gradient = Enzyme.autodiff(Enzyme.Reverse, jacobian, Enzyme.Active(x))[1][1]
        @test gradient ≈ logistic(-x) - logistic(x) atol = 2eps(Float64)
        iszero(x) && @test iszero(gradient)
    end
end

# What native Enzyme differentiates where a vector loop calls the softplus
# (`_vector_softplus_call`) or its nonpositive twin: the rules, on every Enzyme.
# Their derivatives are the logistic, in a `@simd` loop, at either signed zero,
# in the logistic logarithm's spelling `-softplus(-x)` and in a plate cell's
# `-softplus(ifelse(y, -e, e))`, where the compiler folds
# `abs(ifelse(y, -e, e))` to `abs(e)`. Enzyme differentiating the value's
# `max` and `abs` there gave `3/2` or `1/2`, not `1/2` or `-1/2`.
function softplus_loop_sum(f::F, x::Vector{Float64}) where {F}
    total = 0.0
    @inbounds @simd for i in eachindex(x)
        total += f(x[i])
    end
    total
end
function softplus_loop_gradient(f, x)
    dx = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(softplus_loop_sum), Enzyme.Active,
                    Enzyme.Const(f), Enzyme.Duplicated(x, dx))
    dx
end
@testset "native Enzyme differentiates the vector softplus rules" begin
    RKS = ReactiveKernels
    f = RKS._vector_softplus_call
    x = collect(range(-30.0, 30.0; length = 4_001))
    @test all(v -> f(v) === RKS._vector_softplus(v), x)
    called = softplus_loop_gradient(f, x)
    @test all(i -> isapprox(called[i], logistic(x[i]); rtol = 1e-12), eachindex(x))
    for v in (-Inf, -1000.0, -40.0, -1.0, -eps(), prevfloat(0.0), -0.0, 0.0, nextfloat(0.0),
              eps(), 1.0, 34.0, 40.0, 1000.0, Inf)
        dref = setprecision(() -> Float64(inv(1 + exp(-BigFloat(v)))), BigFloat, 512)
        reverse = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f),
                                  Enzyme.Active, Enzyme.Active(v))
        @test reverse[2] === f(v)
        @test reverse[1][1] ≈ dref rtol = 1e-12
    end
    logistic_log(v) = -f(-v)
    for v in (-0.0, 0.0)
        @test Enzyme.autodiff(Enzyme.Reverse, logistic_log, Enzyme.Active(v))[1][1] ≈ 0.5 rtol = 1e-12
    end
    cell(y, e) = -f(ifelse(y, -e, e))
    for y in (true, false), e in (-0.0, 0.0)
        @test Enzyme.autodiff(Enzyme.Reverse, cell, Enzyme.Const(y), Enzyme.Active(e))[1][2] ≈
              (y ? 0.5 : -0.5) rtol = 1e-12
    end
    g = RKS._vector_softplus_nonpositive_call
    x = -collect(range(0.0, 30.0; length = 4_001))
    @test all(v -> g(v) === RKS._vector_softplus_nonpositive(v), x)
    called = softplus_loop_gradient(g, x)
    @test all(i -> isapprox(called[i], logistic(x[i]); rtol = 1e-12), eachindex(x))
    for v in (-Inf, -1000.0, -745.2, -40.0, -1.0, -eps(), prevfloat(0.0), -0.0, 0.0)
        dref = setprecision(() -> Float64(inv(1 + exp(-BigFloat(v)))), BigFloat, 512)
        @test Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(g), Enzyme.Active,
                              Enzyme.Active(v))[1][1] ≈ dref rtol = 1e-12
    end
end

# A summed plate over the owned softplus, over LogExpFunctions' softplus, and a
# plate that keeps its cells; a broadcast under a dot product.
@kernel owned_sum(y::Vector{Bool}, eta::Vector{Float64}) = begin
    cells = plate(y, eta) do yi, ei
        -rk_log1pexp(ifelse(yi, -ei, ei))
    end
    total::Float64 = sum(cells)
    return total
end
@kernel foreign_sum(x::Vector{Float64}) = begin
    cells = plate(x) do xi
        log1pexp(xi)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel kept_cells(x::Vector{Float64}) = begin
    cells = plate(x) do xi
        rk_log1pexp(xi)
    end
    return cells
end
@kernel weighted_softplus(n::Vector{Float64}, x::Vector{Float64}) = begin
    total::Float64 = dot(n, log1pexp.(x))
    return total
end
# Cells and a broadcast that also call Base's `log`, which keeps a loop scalar.
@kernel mixed_cells(y::Vector{Bool}, eta::Vector{Float64}, w::Vector{Float64}) = begin
    cells = plate(y, eta, w) do yi, ei, wi
        -rk_log1pexp(ifelse(yi, -ei, ei)) + log(wi)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel weighted_cells(y::Vector{Bool}, eta::Vector{Float64}, w::Vector{Float64}) = begin
    cells = plate(y, eta, w) do yi, ei, wi
        -rk_log1pexp(ifelse(yi, -ei, ei)) * wi
    end
    total::Float64 = sum(cells)
    return total
end
@kernel fused_broadcast(eta::Vector{Float64}, w::Vector{Float64}) = begin
    total::Float64 = sum(log1pexp.(eta) .+ log.(w))
    return total
end
@kernel scanned_cells(X::Matrix{Float64}) = begin
    cells = plate(eachcol(X)) do xs
        history = scan(xs; init = 0.0) do carry, x
            next = carry + rk_log1pexp(x)
            (next, next)
        end
        last(history)
    end
    total::Float64 = sum(cells)
    return total
end

vector_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += ReactiveKernels._vector_softplus(x[i]); end; s)
scalar_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += rk_log1pexp(x[i]); end; s)
function _loop_llvm(f, types = Tuple{Vector{Float64}})
    io = IOBuffer()
    code_llvm(io, f, types; debuginfo = :none)
    String(take!(io))
end
# Whether bounds checks are forced on and the compiled loop still holds one.
_forced_bounds_error(code) = Base.JLOptions().check_bounds == 1 &&
    occursin(r"\b(?:call|invoke)\b[^@\n]*@\w*bounds_?error\w*\(", code)
_has_vector_doubles(code) = occursin(r"<\d+ x double>", code)
_loop_width(code) = maximum((parse(Int, m.captures[1]) for m in eachmatch(r"<(\d+) x double>", code)); init = 1)
_ulps(a, b) = a == b ? 0.0 : abs(a - b) / eps(abs(b))

@testset "the vector softplus's log1p of a number between 0 and 1" begin
    f = ReactiveKernels._vector_log1p_unit
    edge = sqrt(2.0) - 1
    grid = (0.0, nextfloat(0.0), floatmin(), 1e-300, eps() / 4, eps() / 2, eps(), prevfloat(1.0), 1.0,
            [nextfloat(edge, k) for k in -40:40]..., exp10.(range(-20, 0; length = 4_001))...,
            range(0.0, 1.0; length = 20_001)...)
    setprecision(BigFloat, 256) do
        @test maximum(q -> q == 0 ? 0.0 : Float64(abs(f(q) - log1p(big(q))) / eps(Float64(log1p(big(q))))), grid) < 1
    end
    @test f(0.0) === 0.0 && f(nextfloat(0.0)) === nextfloat(0.0) && f(1.0) === log(2.0) && isnan(f(NaN))
end

@testset "the vector softplus's exponential of a number that is not positive" begin
    f = ReactiveKernels._vector_exp_nonpositive
    setprecision(BigFloat, 256) do
        error(x) = Float64(abs(f(x) - exp(big(x))) / eps(Float64(exp(big(x)))))
        @test maximum(error, range(-745.0, 0.0; length = 20_001)) < 1.1
        @test maximum(error, range(-1.0, 0.0; length = 20_001)) < 1.1
    end
    @test f(0.0) === f(-0.0) === 1.0 && f(-700.0) === exp(-700.0)
    # The smallest positive number, and 0 below it.
    @test f(-745.13) === nextfloat(0.0) && f(-746.0) === f(-1000.0) === f(-Inf) === 0.0
    @test isnan(f(NaN))
end

@testset "a vector loop computes softplus with the vector rule" begin
    vs = ReactiveKernels._vector_softplus
    @test vs isa ScalarDerivativeRule
    # Its value: one unit in the last place from the owned softplus, the same
    # tails, and the authored partial unchanged.
    grid = (range(-800.0, 800.0; length = 40_001)..., -745.2, -745.0, -40.0, -37.0, -1.0, -0.0, 0.0, 1.0,
            33.9, 34.0, 40.0, 700.0, 1e300, -1e300)
    @test maximum(x -> _ulps(vs(x), rk_log1pexp(x)), grid) <= 1.0
    setprecision(BigFloat, 512) do
        for x in (-700.0, -40.0, -20.0, -1.0, -eps(), -0.0, 0.0, eps(), 1.0, 20.0, 40.0, 700.0, 1000.0)
            @test vs(x) ≈ Float64(log1p(exp(BigFloat(x)))) rtol = 2eps(Float64)
        end
    end
    @test vs(40.0) === 40.0 && vs(-40.0) === exp(-40.0) && vs(1e300) === 1e300
    @test vs(-Inf) === 0.0 && vs(Inf) === Inf && isnan(vs(NaN)) && vs(-1000.0) === 0.0
    for x in (-800.0, -37.5, -1.0, 0.0, 0.3, 34.5, 800.0, -Inf, Inf)
        @test derivative_cut(vs, (true,), x) === derivative_cut(rk_log1pexp, (true,), x)
    end
    # Any other argument keeps the function the source names.
    @test ReactiveKernels._vector_rk_log1pexp(0.5f0) === rk_log1pexp(0.5f0)
    @test ReactiveKernels._vector_log1pexp(0.5f0) === log1pexp(0.5f0)
    @test ReactiveKernels._vector_log1pexp(big"0.5") == log1pexp(big"0.5")
    @test ReactiveKernels._vector_log1pexp(0.5) === vs(0.5) === ReactiveKernels._vector_rk_log1pexp(0.5)

    # Forced bounds checks can leave an error path in the indexed loop
    # and keep even the vector rule scalar. Require evidence of that path.
    vector_code = _loop_llvm(vector_sum)
    scalar_code = _loop_llvm(scalar_sum)
    @test !isempty(vector_code) && !isempty(scalar_code)
    @test _has_vector_doubles(vector_code) || _forced_bounds_error(vector_code)
    @test !_has_vector_doubles(scalar_code)

    # The swap needs a CPU whose vectors hold at least four doubles: with two
    # the vector softplus would be level with the source's at best.
    twin = ReactiveKernels._vector_softplus_twin
    @test twin(log1pexp, 2) === nothing && twin(rk_log1pexp, 2) === nothing
    @test twin(log1pexp, 4) === :_vector_log1pexp && twin(rk_log1pexp, 8) === :_vector_rk_log1pexp
    @test twin(exp, 8) === nothing && twin(logistic, 8) === nothing
    # The width is read from the loop this process compiles, not from the CPU.
    compiled = _loop_width(vector_code)
    @test ReactiveKernels._vector_doubles() == compiled
    wide = ReactiveKernels._vector_doubles() >= ReactiveKernels._VECTOR_SOFTPLUS_DOUBLES
    @test twin(log1pexp) === (wide ? :_vector_log1pexp : nothing)

    # Which programs call it there: a summed plate's cells, whether the cell is
    # an expression or one call, and a broadcast. A plate that keeps its cells
    # and a cell that runs a scan keep the source's softplus.
    @test occursin("_vector_rk_log1pexp", string(code_expr(prepare(owned_sum)))) == wide
    @test occursin("_vector_log1pexp", string(code_expr(prepare(foreign_sum)))) == wide
    @test occursin("_vector_rk_log1pexp", string(code_expr(prepare(softplus_total)))) == wide
    @test !occursin("_vector_", string(code_expr(prepare(kept_cells))))
    @test !occursin("_vector_", string(code_expr(prepare(scanned_cells))))
    x0 = [-0.2, 0.3, 40.0]; n0 = [1.0, 2.0, 3.0]
    weighted = prepare_nonallocating(weighted_softplus, n0, x0)
    @test occursin("_vector_log1pexp", string(code_expr(weighted))) == wide
    X0 = reshape([sin(i) * 20 for i in 1:12], 4, 3)
    @test prepare(scanned_cells)(X0) ≈ sum(log1pexp, X0)

    # One call that keeps the loop scalar makes the vector softplus the slower
    # one (a cell with Base's `log` beside it took twice as long), so such a
    # cell and such a fused broadcast keep the source's softplus.
    y0 = [true, false, true]; w0 = [0.5, 1.5, 2.5]
    @test occursin("_vector_rk_log1pexp", string(code_expr(prepare(weighted_cells)))) == wide
    @test !occursin("_vector_", string(code_expr(prepare(mixed_cells))))
    @test !occursin("_vector_", string(code_expr(prepare_nonallocating(fused_broadcast, x0, w0))))
    signed0 = ifelse.(y0, -x0, x0)
    @test prepare(weighted_cells)(y0, x0, w0) ≈ -sum(log1pexp.(signed0) .* w0)
    @test prepare(mixed_cells)(y0, x0, w0) ≈ sum(log.(w0) .- log1pexp.(signed0))
    @test prepare_nonallocating(fused_broadcast, x0, w0)(x0, w0) ≈ sum(log1pexp.(x0) .+ log.(w0))
    safe = ReactiveKernels._vector_safe_cell
    ref(m, n) = GlobalRef(m, n)
    @test safe(:(total = $(ref(Base, :+))(total, $(ref(ReactiveKernels, :rk_log1pexp))($(ref(Base, :-))(x)))))
    @test safe(:(v = $(ref(Base, :*))(__constants__[2], $(ref(Base, :ifelse))(b, x, y))))
    @test !safe(:(v = $(ref(Base, :log))(x)))                       # a call that stays scalar
    @test !safe(:(v = f(x)))                                        # a call it cannot name
    @test !safe(:(v = data[i]))                                     # an indexed read
    @test !safe(:(v = b ? x : y)) && !safe(:(b && $(ref(Base, :-))(x)))   # a lazy branch
    @test !safe(:(for j in 1:3; v = x; end))                        # a loop of its own
    operand = ReactiveKernels._vector_safe_broadcast
    negated = typeof(Base.Broadcast.broadcasted(-, x0))
    logged = typeof(Base.Broadcast.broadcasted(log, x0))
    @test operand((Vector{Float64},)) && operand((Vector{Float64}, Float64)) && operand((negated,))
    @test !operand((logged,)) && !operand((Vector{Any},))
    @test !operand((typeof(Base.Broadcast.broadcasted(+, x0, Base.Broadcast.broadcasted(log, x0))),))

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for enabled in (false, true), n in (0, 1, 7, 513)
        x = [sin(i) * 30 for i in 1:n]; y = [isodd(i) for i in 1:n]; w = [1.0 + i % 3 for i in 1:n]
        signed = ifelse.(y, -x, x)
        with_plate_reverse(enabled) do
            @test prepare(owned_sum)(y, x) ≈ -sum(log1pexp, signed; init = 0.0)
            @test prepare(foreign_sum)(x) ≈ sum(log1pexp, x; init = 0.0)
            @test prepare(kept_cells)(x) == rk_log1pexp.(x)
            @test prepare_nonallocating(weighted_softplus, w, x)(w, x) ≈ dot(w, log1pexp.(x))
            g = fill(99.0, n)
            op = prepare_ad(prepare(owned_sum), backend, y, x; active = :eta)
            value, gradient = ad_value_and_gradient!(op, g, y, x)
            @test value ≈ -sum(log1pexp, signed; init = 0.0)
            @test gradient ≈ -ifelse.(y, -1.0, 1.0) .* logistic.(signed)
            op = prepare_ad(prepare(foreign_sum), backend, x; active = :x)
            value, gradient = ad_value_and_gradient!(op, g, x)
            @test value ≈ sum(log1pexp, x; init = 0.0)
            @test gradient ≈ logistic.(x)
            op = prepare_ad(prepare_nonallocating(weighted_softplus, w, x), backend, w, x; active = :x)
            value, gradient = ad_value_and_gradient!(op, g, w, x)
            @test value ≈ dot(w, log1pexp.(x))
            @test gradient ≈ w .* logistic.(x)
        end
    end
    # At a linear predictor of zero, of either sign, the gradient is the
    # logistic's 1/2, whichever derivative native Enzyme takes of the cells'
    # softplus: the rule's partial or the vector recipe's own.
    let y = [true, false, true, false, true], x = [0.0, 0.0, -0.0, -0.0, 0.25]
        signed = ifelse.(y, -x, x)
        for enabled in (false, true)
            with_plate_reverse(enabled) do
                g = fill(99.0, length(x))
                op = prepare_ad(prepare(owned_sum), backend, y, x; active = :eta)
                @test ad_value_and_gradient!(op, g, y, x)[2] ≈
                      -ifelse.(y, -1.0, 1.0) .* logistic.(signed) rtol = 1e-12
                op = prepare_ad(prepare(foreign_sum), backend, x; active = :x)
                @test ad_value_and_gradient!(op, g, x)[2] ≈ logistic.(x) rtol = 1e-12
            end
        end
    end

    # The generated plate reverse reads a vector softplus call as the rule.
    @test last(only(plate_reverse_report(prepare(owned_sum), 2))) == "rule"
    @test last(only(plate_reverse_report(prepare(foreign_sum), 1))) == "rule"

    # Each vector wrapper must recover its own scalar function. For Float32
    # inputs only rk_log1pexp returns Float64, so it cannot use a Float32 table.
    formula = ReactiveKernels._indexed_formula
    for (source, wrapper) in ((ref(parentmodule(log1pexp), :log1pexp), :_vector_log1pexp),
                              (ref(ReactiveKernels, :rk_log1pexp), :_vector_rk_log1pexp))
        for f in (source, ref(ReactiveKernels, wrapper))
            @test formula(Expr(:call, f, :x), :x) == (source.name, :input)
        end
    end
end

# A dotted softplus that makes its own array, in every spelling, and the calls
# that keep Base's loop beside it.
@kernel dotted_softplus(x) = begin y = log1pexp.(x) end
@kernel dotted_owned(x) = begin y = rk_log1pexp.(x) end
@kernel dotted_log1p(x) = begin y = log1p.(exp.(x)) end
@kernel dotted_log(x) = begin y = log.(1 .+ exp.(x)) end
@kernel dotted_logistic(x) = begin y = log.(logistic.(x)) end
@kernel dotted_complement(x) = begin y = log1p.(-logistic.(x)) end
@kernel dotted_written(x) = begin y = log.(1 ./ (1 .+ exp.(-x))) end
@kernel dotted_written_complement(x) = begin y = log1p.(-(1 ./ (1 .+ exp.(-x)))) end
@kernel dotted_total(x) = begin s = sum(log.(logistic.(x))) end
@kernel dotted_linear(x, a, b) = begin y = log1pexp.(a .+ b .* x) end
@kernel dotted_beside_sine(x) = begin y = log1pexp.(1 .+ sin.(x)) end
@kernel dotted_fused(x, w) = begin y = log1pexp.(x) .+ log.(w) end
@kernel dotted_twice(x) = begin y = log1pexp.(1 .+ log1pexp.(x)) end
@kernel dotted_exponential(x) = begin y = exp.(x) end
@kernel dotted_nonpositive(x) = begin y = rk_log1pexp_nonpositive.(x) end
# With a declared input type the check for type stability follows the whole call.
@kernel typed_softplus(x::Vector{Float64}) = begin y = log1pexp.(x) end
@kernel typed_logistic(x::Vector{Float64}) = begin y = log.(logistic.(x)) end
@kernel typed_total(x::Vector{Float64}) = begin s::Float64 = sum(log1p.(-(1 ./ (1 .+ exp.(-x))))) end
@kernel typed_nonpositive(x::Vector{Float64}) = begin y = rk_log1pexp_nonpositive.(x) end
# Arrays whose type has its own broadcast of the function.
struct OwnSoftplus <: AbstractVector{Float64}
    data::Vector{Float64}
end
struct OwnOperand <: AbstractVector{Float64}
    data::Vector{Float64}
end
# Its lazy call has the types that Julia's own has, and other values.
struct OwnScale <: AbstractVector{Float64}
    data::Vector{Float64}
    scale::Float64
end
Base.size(x::OwnScale) = size(x.data)
Base.getindex(x::OwnScale, i::Int) = x.data[i] * x.scale
Base.broadcasted(::typeof(log1pexp), x::OwnScale) = Base.Broadcast.Broadcasted(
    Base.Broadcast.DefaultArrayStyle{1}(), log1pexp, (OwnScale(x.data, x.scale / 2),), nothing)
# A view of Julia's own array by indices of a type of its own.
struct OwnIndices <: AbstractVector{Int}
    n::Int
end
Base.size(i::OwnIndices) = (i.n,)
Base.getindex(::OwnIndices, j::Int) = j
const OwnView = SubArray{Float64,1,Vector{Float64},Tuple{OwnIndices}}
Base.broadcasted(::typeof(log1pexp), x::OwnView) = Base.broadcasted(abs, x)
# The result's array is of its own choice too.
struct OwnResult <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::OwnResult) = size(x.data)
Base.getindex(x::OwnResult, i::Int) = x.data[i]
Base.similar(bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1},A,typeof(log1pexp),Tuple{OwnResult}},
             ::Type{Float64}) where {A} = view(Vector{Float64}(undef, length(bc)), :)
Base.size(x::Union{OwnSoftplus,OwnOperand}) = size(x.data)
Base.getindex(x::Union{OwnSoftplus,OwnOperand}, i::Int) = x.data[i]
Base.broadcasted(::typeof(log1pexp), x::OwnSoftplus) = Base.broadcasted(abs, x.data)
Base.broadcasted(::typeof(log1pexp), x::OwnOperand) = Base.broadcasted(log1pexp, Base.broadcasted(*, 0.5, x.data))

@testset "a dotted softplus that makes its own array is a vector loop" begin
    RKS = ReactiveKernels
    wide = RKS._vector_doubles() >= RKS._VECTOR_SOFTPLUS_DOUBLES
    point(i) = 3 * sin(i) * i
    tails = [-800.0, -745.2, -40.0, -37.0, -5.0, -0.5, -0.0, 0.0, 0.3, 12.0, 34.0, 40.0, 710.0, 800.0, Inf, -Inf, NaN]
    near(got, want) = axes(got) == axes(want) && typeof(got) == typeof(want) &&
        all(isequal(a, b) || _ulps(a, b) <= 2 for (a, b) in zip(got, want))
    # The vector softplus is two steps from `LogExpFunctions.log1pexp` at the
    # first three (Julia 1.10), and two from `rk_log1pexp` at the last two.
    apart = repeat([0.001488, 0.006222, 0.010214, 0.0013441836354236014, 0.0286135416666497], 5)
    # Each entry lies within 1.6 units in the last place of the exact value. (The
    # vector softplus reaches 1.5, below about -708; Julia's function 1.4.)
    exact(f, x) = f === loglogistic ? -log1p(exp(-big(x))) : f === log1mlogistic ? -log1p(exp(big(x))) : log1p(exp(big(x)))
    right(got, f, x) = all(zip(got, x)) do (y, xi)
        e = exact(f, xi)
        isequal(y, Float64(e)) || abs(y - e) / eps(Float64(e)) <= 1.6
    end
    spellings = ((dotted_softplus, log1pexp, "_vector_log1pexp"), (dotted_owned, rk_log1pexp, "_vector_rk_log1pexp"),
                 (dotted_log1p, log1pexp, "_vector_log1p_of"), (dotted_log, log1pexp, "_vector_log_one_plus_of"),
                 (dotted_logistic, loglogistic, "_vector_log_of"), (dotted_complement, log1mlogistic, "_vector_log1p_neg_of"),
                 (dotted_written, loglogistic, "_vector_log_sigmoid"),
                 (dotted_written_complement, log1mlogistic, "_vector_log1m_sigmoid"))
    for (kernel, f, twin) in spellings
        k = prepare(kernel)
        @test occursin("_vector_materialize", string(code_expr(k))) == wide
        @test occursin(twin * ",", string(code_expr(k))) == wide
        for x in (tails, apart, (point.(1:n) for n in (0, 1, 3, 4, 7, 8, 9, 513))..., view(repeat(tails, 2), 2:33),
                  view(repeat(tails, 2), 1:3:34), reshape(point.(1:60), 20, 3), view(reshape(point.(1:60), 20, 3), 2:19, 1:2))
            @test near(k(x), f.(x))
            @test near(prepare_nonallocating(kernel, x)(x), f.(x))
            @test right(k(x), f, x)
            @test right(prepare_nonallocating(kernel, x)(x), f, x)
        end
        # Over so few entries Base's loop is the faster one, so the digits are the source's.
        @test k([0.3, -40.0, 12.5]) == f.([0.3, -40.0, 12.5])
        @test prepare_nonallocating(kernel, tails)([0.3, -40.0, 12.5]) == f.([0.3, -40.0, 12.5])
        # Another number type keeps the source's function.
        for x in (Float32[-3, 0, 5, 40, 2], [-3, 0, 5, 40, 2], big.([-3.0, 0, 5, 40, 2]))
            @test isequal(k(x), f.(x)) && typeof(k(x)) == typeof(f.(x))
        end
    end
    # The sum of such an array, in both preparations.
    let x = point.(1:513)
        @test occursin("_vector_materialize", string(code_expr(prepare(dotted_total)))) == wide
        @test occursin("_vector_lazy", string(code_expr(prepare_nonallocating(dotted_total, x)))) == wide
        @test prepare(dotted_total)(x) ≈ sum(loglogistic, x) rtol = 1e-14
        @test prepare_nonallocating(dotted_total, x)(x) ≈ sum(loglogistic, x) rtol = 1e-14
    end

    # The same call gives the same numbers from a fresh array and from a reused
    # one, on the first call and on every later one, whatever the length before.
    # At these arguments the two functions differ in the last digit.
    for n in (1, 3, 4, 7, 8, 16), before in (1, 8, 40)
        x = apart[1:n]; other = fill(0.3, before)
        for (kernel, more) in ((dotted_softplus, ()), (dotted_logistic, ()), (dotted_linear, ([0.0], 1.0)),
                               (dotted_linear, (0.0, 1.0)), (dotted_linear, (zeros(n), 1.0)))
            want = prepare(kernel)(x, more...)
            fresh = prepare_nonallocating(kernel, x, more...)
            @test isequal(copy(fresh(x, more...)), want) && isequal(copy(fresh(x, more...)), want)
            length(more) == 2 && length(more[1]) == n > 1 && continue
            resized = prepare_nonallocating(kernel, other, more...); resized(other, more...)
            @test isequal(copy(resized(x, more...)), want) && isequal(copy(resized(x, more...)), want)
        end
    end

    # Such a kernel is type stable down to the loop, with and without a declared
    # input type: nothing in the call asks the compiler.
    let x = point.(1:40), X = reshape(point.(1:40), 8, 5)
        for (kernel, f, arguments) in (
                (dotted_softplus, x -> log1pexp.(x), ((x,), (view(x, 2:30),), (X,))),
                (typed_softplus, x -> log1pexp.(x), ((x,),)),
                (dotted_logistic, x -> loglogistic.(x), ((x,), (X,))),
                (typed_logistic, x -> loglogistic.(x), ((x,),)),
                (typed_total, x -> sum(log1mlogistic, x), ((x,),)),
                (dotted_nonpositive, x -> rk_log1pexp_nonpositive.(x), ((-abs.(x),),)),
                (typed_nonpositive, x -> rk_log1pexp_nonpositive.(x), ((-abs.(x),),)),
                (dotted_linear, (x, a, b) -> log1pexp.(a .+ b .* x), ((x, [0.5], 1.0), (X, point.(1:8), 1.0)))),
            args in arguments
            want = f(args...)
            same(got) = got isa Number ? isapprox(got, want; rtol = 1e-14) : near(got, want)
            @test same(prepare(kernel; type_stability = :error)(args...))
            @test same(prepare_nonallocating(kernel, args...; type_stability = :error)(args...))
        end
    end

    # A kernel loaded with a package is called before this process has prepared
    # one, and again after it has.
    for n in (1, 3, 4, 5, 6, 7, 8, 16)
        x = apart[1:n]; k = prepare(dotted_softplus); reused = prepare_nonallocating(dotted_softplus, x)
        want, asked = k(x), RKS._VECTOR_FOLDS[]
        try
            for f in (k, reused)
                RKS._VECTOR_FOLDS[] = 0
                @test isequal(copy(f(x)), want)
            end
        finally
            RKS._VECTOR_FOLDS[] = asked
        end
    end

    # Arithmetic of numbers and of arrays of the result's own axes, or of one
    # entry over a vector, stays in the vector loop. A column spread over a
    # matrix, or a call that keeps the loop scalar, keeps the source's call, bit
    # for bit.
    linear = prepare(dotted_linear)
    let x = point.(1:40), X = reshape(point.(1:40), 8, 5), column = point.(1:8)
        @test near(linear(x, 0.5, -1.25), log1pexp.(0.5 .+ -1.25 .* x))
        @test near(linear(x, reverse(x), 2.0), log1pexp.(reverse(x) .+ 2.0 .* x))
        @test linear(X, column, 2.0) == log1pexp.(column .+ 2.0 .* X)
        @test prepare_nonallocating(dotted_linear, X, column, 2.0)(X, column, 2.0) == log1pexp.(column .+ 2.0 .* X)
        @test near(linear(x, [0.5], 1.0), log1pexp.([0.5] .+ 1.0 .* x))
        @test linear(column, column', 1.0) == log1pexp.(column' .+ 1.0 .* column)
        @test prepare(dotted_beside_sine)(x) == log1pexp.(1 .+ sin.(x))
        @test prepare(dotted_twice)(x) == prepare_nonallocating(dotted_twice, x)(x) == log1pexp.(1 .+ log1pexp.(x))
        @test prepare(dotted_fused)(x, abs.(x) .+ 1) == log1pexp.(x) .+ log.(abs.(x) .+ 1)
        @test_throws DimensionMismatch linear(x, column, 1.0)
        @test_throws DimensionMismatch linear(x, Float64[], 1.0)
    end
    @test !occursin("_vector_", string(code_expr(prepare(dotted_fused))))
    @test !occursin("_vector_", string(code_expr(prepare(dotted_exponential))))
    @test linear(0.7, 0.5, -1.25) === log1pexp(0.5 + -1.25 * 0.7)

    # An author's own broadcast of the function is asked, and answers.
    for own in (OwnSoftplus(point.(1:40)), OwnOperand(point.(1:40)), OwnScale(point.(1:40), 1.0),
                view(point.(1:40), OwnIndices(40)), OwnResult(point.(1:40)), OwnResult([0.5]))
        want = log1pexp.(own)
        @test near(prepare(dotted_softplus)(own), want)
        @test near(prepare(dotted_softplus; type_stability = :error)(own), want)
        @test near(prepare_nonallocating(dotted_softplus, own)(own), want)
    end
    @test prepare(dotted_softplus)(OwnSoftplus(fill(-2.0, 8))) == fill(2.0, 8)

    # Beyond its contract the softplus of a nonpositive argument is
    # `log1p(exp(x))`, finite as long as `exp(x)` is.
    let x = [-3.0, 0.0, 5.0, 36.0, 699.0, 700.5, 706.8, 707.0, 708.0, 709.7, 709.79, 800.0, Inf, -Inf, NaN]
        want = log1p.(exp.(x))
        @test near(prepare(dotted_nonpositive)(x), want)
        @test near(prepare_nonallocating(dotted_nonpositive, x)(x), want)
    end

    # The loop is vector code, and its type is known.
    if wide
        x = point.(1:64); lazy = Base.Broadcast.broadcasted(log1pexp, x)
        io = IOBuffer()
        code_llvm(io, RKS._materialize_direct!, Tuple{Vector{Float64},typeof(Base.Broadcast.instantiate(
            Base.Broadcast.broadcasted(RKS._vector_log1pexp, x)))}; debuginfo = :none)
        @test occursin(r"<\d+ x double>", String(take!(io)))
        @test @inferred(RKS._vector_materialize(RKS._vector_log1pexp, lazy)) isa Vector{Float64}
    end

    # Enzyme applied to the prepared kernel runs the source's call: its slopes
    # are those of the call as the source has it.
    let x = point.(1:40), k = prepare(dotted_logistic)
        slope(f) = (g = zero(x); Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Duplicated(copy(x), g)); g)
        @test all(isapprox.(slope(x -> sum(k(x))), logistic.(-x); rtol = 1e-14))
    end
end

# A Bernoulli-logit cell spelled with the softplus of `-|t|`, as a stable law
# writes it: `log1pexp(t) = max(t, 0) + log1pexp(-|t|)`.
@kernel nonpositive_cells(y::Vector{Float64}, x::Vector{Float64}, a::Float64) = begin
    cells = plate(y, x) do yi, xi
        t = a * xi
        positive = t > 0
        yi * t - ifelse(positive, t, 0.0) - rk_log1pexp_nonpositive(ifelse(positive, -t, t))
    end
    total::Float64 = sum(cells)
    return total
end

@kernel nonpositive_total(x::Vector{Float64}) = begin
    cells = plate(x) do xi
        rk_log1pexp_nonpositive(xi)
    end
    total::Float64 = sum(cells)
end

@testset "the softplus of an argument that is never positive" begin
    f = rk_log1pexp_nonpositive
    vf = ReactiveKernels._vector_softplus_nonpositive
    @test f isa ScalarDerivativeRule && vf isa ScalarDerivativeRule
    # `rk_log1pexp`'s value and partial bit for bit wherever the argument is
    # not positive, tails and both zeros included, and its own primal's value.
    grid = (range(-800.0, 0.0; length = 40_001)..., -1e300, -745.2, -745.0, -40.0,
            prevfloat(-37.0), -37.0, nextfloat(-37.0), -1.0, -eps(), -floatmin(), -0.0, 0.0, -Inf)
    for x in grid
        @test f(x) === rk_log1pexp(x)
        @test derivative_cut(f, (true,), x) === derivative_cut(rk_log1pexp, (true,), x)
        @test derivative_cut(vf, (true,), x) === derivative_cut(rk_log1pexp, (true,), x)
        # The vector twin takes the general `exp` and `log1p`, because a positive
        # argument is allowed, and the vector softplus those for its range.
        @test _ulps(vf(x), ReactiveKernels._vector_softplus(x)) <= 2
    end
    @test isnan(f(NaN)) && all(isnan, derivative_cut(f, (true,), NaN))
    # A positive argument is outside its contract: it is `log1p(exp(x))`, also
    # in a vector loop and beside its partial.
    @test f(1.0) === log1p(exp(1.0)) && f(800.0) === Inf
    joint = ReactiveKernels._vector_softplus_nonpositive_joint
    for x in (699.0, 706.8, 707.0, 708.0, 709.7)
        @test f(x) === x
        @test vf(x) === x
        @test derivative_cut(joint, (true,), x) === (x, 1.0)
    end
    @test vf(709.79) === vf(800.0) === Inf && isnan(vf(NaN))
    @test prepare(nonpositive_total)(fill(708.0, 21)) === 708.0 * 21
    # Ordinary AD of a function that calls it uses its rule's partial.
    for x in (-50.0, -1.0, -0.0, 0.0), seed in (-1.3, 1.0)
        partial = last(derivative_cut(rk_log1pexp, (true,), x))
        @test Enzyme.autodiff(Enzyme.Reverse, z -> seed * f(z), Enzyme.Active(x))[1][1] === seed * partial
        @test Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Duplicated(x, seed))[1] === seed * partial
    end
    # A non-Float64 argument keeps the source's function outside a vector loop.
    @test ReactiveKernels._vector_rk_log1pexp_nonpositive(-0.5f0) === f(-0.5f0)
    @test ReactiveKernels._vector_rk_log1pexp_nonpositive(-0.5) === vf(-0.5)
    @test f(-0.5f0) === log1p(Float64(exp(-0.5f0)))

    twin = ReactiveKernels._vector_softplus_twin
    @test twin(f, 2) === nothing && twin(f, 4) === :_vector_rk_log1pexp_nonpositive
    wide = ReactiveKernels._vector_doubles() >= ReactiveKernels._VECTOR_SOFTPLUS_DOUBLES
    @test occursin("_vector_rk_log1pexp_nonpositive", string(code_expr(prepare(nonpositive_cells)))) == wide
    formula = ReactiveKernels._indexed_formula
    for g in (GlobalRef(ReactiveKernels, :rk_log1pexp_nonpositive),
              GlobalRef(ReactiveKernels, :_vector_rk_log1pexp_nonpositive))
        @test formula(Expr(:call, g, :x), :x) == (:rk_log1pexp_nonpositive, :input)
    end

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for enabled in (false, true), nonallocating in (false, true), n in (0, 1, 7, 513)
        x = [sin(i) * 30 for i in 1:n]; y = [Float64(isodd(i)) for i in 1:n]
        for a in (0.7, -1.3, 40.0, 0.0)
            t = a .* x
            reference = sum(y .* t .- log1pexp.(t); init = 0.0)
            with_plate_reverse(enabled) do
                k = nonallocating ? prepare_nonallocating(nonpositive_cells, y, x, a) : prepare(nonpositive_cells)
                @test k(y, x, a) ≈ reference rtol = 1e-13 atol = 1e-13
                op = prepare_ad(k, backend, y, x, a; active = :a)
                value, gradient = ad_value_and_gradient(op, y, x, a)
                @test value ≈ reference rtol = 1e-13 atol = 1e-13
                @test gradient ≈ sum((y .- logistic.(t)) .* x; init = 0.0) rtol = 1e-12 atol = 1e-12
            end
        end
    end
    # The generated plate reverse reads the vector twin as its rule.
    @test last(only(plate_reverse_report(prepare(nonpositive_cells), 3))) == "rule"
end

# A summed plate over two vectors with the given cell, and the cell as a
# function of its two values.
macro softplus_cell(name, cell)
    esc(quote
        @kernel $name(x::Vector{Float64}, w::Vector{Float64}) = begin
            cells = plate(x, w) do v, z
                $cell
            end
            total::Float64 = sum(cells)
            return total
        end
        $(Symbol(name, :_cell))(v, z) = $cell
    end)
end
smooth_term(z) = muladd(z, z, 1.0) / (1.0 + abs(z))

# A softplus beside another term.
@softplus_cell beside_square log1pexp(v) + 0.5 * z^2
@softplus_cell beside_cube log1pexp(v) + 0.5 * z^3
@softplus_cell beside_fourth log1pexp(v) + 0.5 * z^4
@softplus_cell beside_float_power log1pexp(v) + 0.5 * z^2.0
@softplus_cell beside_root log1pexp(v) + sqrt(abs2(z) + 1.0)
@softplus_cell beside_bare_root log1pexp(v) + sqrt(z)
@softplus_cell beside_function log1pexp(v) + smooth_term(z)
@softplus_cell beside_constant log1pexp(v) + log(2.0) * z
@softplus_cell beside_log log1pexp(v) + log(abs2(z) + 1.0)
@softplus_cell beside_log_sum log1pexp(v) + log(exp(z) + exp(-z) + exp(2.0 * z))

# A softplus written out.
@softplus_cell spelled_log1p log1p(exp(v)) + 0.5 * abs2(z)
@softplus_cell spelled_log log(1 + exp(v)) + 0.5 * abs2(z)
@softplus_cell spelled_logistic -log(logistic(-v)) + 0.5 * abs2(z)
@softplus_cell spelled_log1m -log1p(-logistic(v)) + 0.5 * abs2(z)
@softplus_cell spelled_complement -log(1 - logistic(v)) + 0.5 * abs2(z)
@softplus_cell spelled_loglogistic -loglogistic(-v) + 0.5 * abs2(z)
@softplus_cell spelled_log1mlogistic -log1mlogistic(v) + 0.5 * abs2(z)
@softplus_cell spelled_sigmoid -log(1 / (1 + exp(-(-v)))) + 0.5 * abs2(z)
@softplus_cell spelled_sigmoid_complement -log1p(-(1 / (1 + exp(-v)))) + 0.5 * abs2(z)
@softplus_cell spelled_beside_square log1p(exp(v)) + 0.5 * z^2
@softplus_cell spelled_beside_log log1p(exp(v)) + log(abs2(z) + 1.0)
# Any element type: the twins hand every operand that is not a `Float64` to
# the function or helper the cell names.
@kernel spelled_any(x, w) = begin
    cells = plate(x, w) do v, z
        log1p(exp(v)) - log(logistic(z))
    end
    total = sum(cells)
    return total
end
@kernel weighted_loglogistic(n::Vector{Float64}, x::Vector{Float64}) = begin
    total::Float64 = dot(n, loglogistic.(x))
    return total
end
@kernel plain_fifth(x::Vector{Float64}) = begin
    cells = plate(x) do v
        0.5 * v^5
    end
    total::Float64 = sum(cells)
    return total
end

# A sum over each other term by itself, for what the compiler makes of it.
square_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += x[i]^2; end; s)
cube_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += x[i]^3; end; s)
fourth_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += x[i]^4; end; s)
float_power_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += x[i]^2.0; end; s)
root_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += sqrt(abs2(x[i]) + 1.0); end; s)
bare_root_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += sqrt(x[i]); end; s)
function_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += smooth_term(x[i]); end; s)
log_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x); s += log(abs2(x[i]) + 1.0); end; s)
# The same square with the function `^` itself as the callee, which Julia does
# not lower as a literal power.
@eval object_square_sum(x) = (s = 0.0; @inbounds @simd for i in eachindex(x)
    s += $(Expr(:call, ^, :(x[i]), 2)); end; s)
# Vector code as the package reads it: vectors as wide as a softplus loop's
# and no call left.
function _vector_loop(f, types = Tuple{Vector{Float64}})
    code = _loop_llvm(f, types)
    any(l -> occursin(r"\b(?:call|invoke)\b", l) && !occursin("@llvm.", l), eachline(IOBuffer(code))) && return false
    doubles = ReactiveKernels._vector_doubles()
    doubles >= 2 && _loop_width(code) >= doubles
end
_twins(kernel) = sort!(unique!([String(m.match) for m in eachmatch(r"_vector_\w+|_log_exp_sum", string(code_expr(prepare(kernel))))]))

@testset "a softplus cell is vector code beside every call the compiler vectorizes" begin
    wide = ReactiveKernels._vector_doubles() >= ReactiveKernels._VECTOR_SOFTPLUS_DOUBLES
    # With forced bounds checks Julia 1.12.7 emitted a scalar square loop
    # and two-wide arithmetic in the softplus probe. Compare both readings
    # of the same loop. The checks below also require a call-free loop
    # before the kernel can select the vector helper beside that square.
    square = _loop_llvm(square_sum)
    native = ReactiveKernels._llvm_code(square_sum, Tuple{Vector{Float64}})
    @test !isempty(square) && !isempty(native)
    @test _loop_width(square) == _loop_width(native)
    println("Square width from code_llvm ", _loop_width(square), ", from ReactiveKernels ",
            _loop_width(native), ", softplus probe ", ReactiveKernels._vector_doubles())
    @test !_vector_loop(bare_root_sum) && !_vector_loop(log_sum)
    for (kernel, loop) in ((beside_square, square_sum), (beside_cube, cube_sum), (beside_fourth, fourth_sum),
                           (beside_float_power, float_power_sum), (beside_root, root_sum),
                           (beside_bare_root, bare_root_sum), (beside_function, function_sum),
                           (beside_log, log_sum))
        @test ("_vector_log1pexp" in _twins(kernel)) == (wide && _vector_loop(loop))
    end
    # A call of literals alone is a constant of the loop.
    @test ("_vector_log1pexp" in _twins(beside_constant)) == wide
    # The vector logarithm and the vector softplus in one cell.
    @test _twins(beside_log_sum) == (wide ? ["_log_exp_sum", "_vector_log1pexp"] : String[])

    # The answer for one call, against the loop written by hand.
    compiles = ReactiveKernels._vector_compiles
    ref(m, n) = GlobalRef(m, n)
    @test compiles(:($(ref(Base, :^))(z, 2))) == _vector_loop(square_sum)
    @test compiles(:($(ref(Base, :^))(z, 4))) == _vector_loop(fourth_sum)
    @test compiles(:($(ref(Base, :^))(z, 2.0))) == _vector_loop(float_power_sum)
    @test compiles(Expr(:call, ^, :z, 2)) == _vector_loop(object_square_sum)
    @test compiles(:($(ref(Base, :sqrt))($(ref(Base, :+))($(ref(Base, :abs2))(z), 1.0)))) == _vector_loop(root_sum)
    @test compiles(:($(ref(@__MODULE__, :smooth_term))(z))) == _vector_loop(function_sum)
    @test !compiles(:($(ref(Base, :sqrt))(z)))                      # its domain check can throw
    @test !compiles(:($(ref(Base, :log))(z)))                       # a call that stays a call
    # Even a constant is eligible only when the softplus probe is vector code.
    @test compiles(:($(ref(Base, :log))(2.0))) == (ReactiveKernels._vector_doubles() >= 2)
    @test !compiles(:(f(z)))                                        # a callee it cannot name
    @test !compiles(:($(ref(Base, :abs2))(data[i])))                # an indexed read
    @test !compiles(:($(ref(Base, :abs2))(__constants__[2])))       # a table read of unknown type
    scaled = let c = 2.0; z -> c * z end
    @test !compiles(Expr(:call, scaled, :z))                        # a callable with a value of its own
    # One answer per call, whatever names it reads, and none asked for a cell
    # without a softplus.
    asked = length(ReactiveKernels._VECTOR_COMPILED)
    @test compiles(:($(ref(Base, :^))(other, 2))) == compiles(:($(ref(Base, :^))(z, 2)))
    @test prepare(plain_fifth)([0.5, -1.0]) ≈ 0.5 * (0.5^5 - 1.0)
    @test length(ReactiveKernels._VECTOR_COMPILED) == asked

    # Values on plates shorter than one vector and longer, and the error a
    # bare square root raises.
    for kernel_cell in ((beside_square, beside_square_cell), (beside_cube, beside_cube_cell),
                        (beside_fourth, beside_fourth_cell), (beside_float_power, beside_float_power_cell),
                        (beside_root, beside_root_cell), (beside_function, beside_function_cell),
                        (beside_constant, beside_constant_cell), (beside_log, beside_log_cell),
                        (beside_log_sum, beside_log_sum_cell)), n in (0, 1, 7, 513)
        kernel, cell = kernel_cell
        x = [sin(i) * 30 for i in 1:n]; w = [1.5 * cos(i) for i in 1:n]
        @test prepare(kernel)(x, w) ≈ sum(cell.(x, w); init = 0.0) rtol = 1e-13
    end
    @test prepare(beside_bare_root)([0.3, -2.0], [4.0, 9.0]) ≈ log1pexp(0.3) + log1pexp(-2.0) + 5.0
    @test_throws DomainError prepare(beside_bare_root)([0.3, -2.0], [4.0, -9.0])

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for enabled in (false, true)
        with_plate_reverse(enabled) do
            for (kernel, slope) in ((beside_square, identity), (beside_root, z -> z / sqrt(abs2(z) + 1.0)))
                x0 = [-0.2, 0.3, 40.0]; w0 = [0.5, -1.5, 2.5]
                by_x = prepare_ad(prepare(kernel), backend, x0, w0; active = :x)
                by_w = prepare_ad(prepare(kernel), backend, x0, w0; active = :w)
                for n in (0, 7, 513)
                    x = [sin(i) * 30 for i in 1:n]; w = [1.5 * cos(i) for i in 1:n]
                    g = fill(99.0, n)
                    @test ad_value_and_gradient!(by_x, g, x, w)[2] ≈ logistic.(x)
                    @test ad_value_and_gradient!(by_w, g, x, w)[2] ≈ slope.(w)
                end
            end
        end
    end
end

@testset "every spelling of a softplus is the vector softplus in a vector loop" begin
    RKS = ReactiveKernels
    wide = RKS._vector_doubles() >= RKS._VECTOR_SOFTPLUS_DOUBLES
    spellings = ((spelled_log1p, "_vector_log1p_of"),
                 (spelled_log, "_vector_log_one_plus_of"),
                 (spelled_logistic, "_vector_log_of"),
                 (spelled_log1m, "_vector_log1p_neg_of"),
                 (spelled_complement, "_vector_log_one_minus_of"),
                 (spelled_loglogistic, "_vector_loglogistic"),
                 (spelled_log1mlogistic, "_vector_log1mlogistic"),
                 (spelled_sigmoid, "_vector_log_sigmoid"),
                 (spelled_sigmoid_complement, "_vector_log1m_sigmoid"),
                 (spelled_beside_square, "_vector_log1p_of"))
    for (kernel, twin) in spellings
        eligible = kernel !== spelled_beside_square || _vector_loop(square_sum)
        @test _twins(kernel) == (wide && eligible ? [twin] : String[])
        for n in (0, 1, 7, 513)
            x = [sin(i) * 30 for i in 1:n]; w = [1.5 * cos(i) for i in 1:n]
            # The reference is the softplus: several of these spellings lose
            # digits when plain Julia evaluates them as written.
            @test prepare(kernel)(x, w) ≈ sum(log1pexp, x; init = 0.0) + sum(z -> 0.5 * abs2(z), w; init = 0.0) rtol = 1e-13
        end
    end
    # One call that keeps the loop scalar keeps the helper too.
    @test isempty(_twins(spelled_beside_log))
    @test prepare(spelled_beside_log)([0.3, -2.0], [1.0, 2.0]) ≈ sum(spelled_beside_log_cell.([0.3, -2.0], [1.0, 2.0]))

    # Each twin: the helper's value to rounding for a `Float64`, the helper
    # itself for any other operand and for any other function.
    grid = (range(-800.0, 800.0; length = 4001)..., -745.2, -745.0, -40.0, -37.0, -1.0, -0.0, 0.0, 1.0,
            33.9, 34.0, 40.0, 700.0, 1e300, -1e300, Inf, -Inf)
    pairs = ((x -> RKS._vector_log1p_of(exp, x), x -> RKS._rk_log1p_of(exp, x)),
             (x -> RKS._vector_log_one_plus_of(1, exp, x), x -> RKS._rk_log_one_plus_of(1, exp, x)),
             (x -> RKS._vector_log_of(logistic, x), x -> RKS._rk_log_of(logistic, x)),
             (x -> RKS._vector_log1p_neg_of(logistic, x), x -> RKS._rk_log1p_neg_of(logistic, x)),
             (x -> RKS._vector_log_one_minus_of(1, logistic, x), x -> RKS._rk_log_one_minus_of(1, logistic, x)),
             (x -> RKS._vector_log_sigmoid(1, 1, exp, x), x -> RKS._rk_log_sigmoid(1, 1, exp, x)),
             (x -> RKS._vector_log1m_sigmoid(1, 1, exp, x), x -> RKS._rk_log1m_sigmoid(1, 1, exp, x)),
             (RKS._vector_loglogistic, loglogistic), (RKS._vector_log1mlogistic, log1mlogistic))
    for (twin, helper) in pairs
        @test maximum(x -> _ulps(twin(x), helper(x)), grid) <= 1.0
        @test isnan(twin(NaN)) && twin(0.5) isa Float64
    end
    @test RKS._vector_log1p_of(exp, 0.5f0) === RKS._rk_log1p_of(exp, 0.5f0)
    @test RKS._vector_log1p_of(exp, 1 + 2im) === log1p(exp(1 + 2im))
    @test RKS._vector_log1p_of(abs, -0.5) === log1p(0.5)
    @test RKS._vector_log_of(logistic, big"0.5") == loglogistic(big"0.5")
    @test RKS._vector_log_of(exp, 0.5) === 0.5
    @test RKS._vector_log_one_plus_of(big"1", exp, 0.5) isa BigFloat
    @test RKS._vector_loglogistic(0.5f0) === loglogistic(0.5f0)
    @test RKS._vector_log1mlogistic(big"0.5") == log1mlogistic(big"0.5")
    for (T, tolerance) in ((Float32, 1f-5), (BigFloat, 1e-30))
        x = T[-0.2, 0.3, 4.0]; w = T[0.5, -1.5, 2.5]
        value = prepare(spelled_any)(x, w)
        @test value isa T
        @test value ≈ sum(log1pexp, x) - sum(loglogistic, w) rtol = tolerance
    end

    # A broadcast of a logistic logarithm that a non-allocating program
    # materializes by itself, as one of `log1pexp`.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    n0 = [1.0, 2.0, 3.0]; x0 = [-0.2, 0.3, 40.0]
    weighted = prepare_nonallocating(weighted_loglogistic, n0, x0)
    @test occursin("_vector_loglogistic", string(code_expr(weighted))) == wide
    for n in (0, 7, 513)
        x = [sin(i) * 30 for i in 1:n]; w = [1.0 + i % 3 for i in 1:n]
        @test prepare_nonallocating(weighted_loglogistic, w, x)(w, x) ≈ dot(w, loglogistic.(x))
        g = fill(99.0, n)
        op = prepare_ad(prepare_nonallocating(weighted_loglogistic, w, x), backend, w, x; active = :x)
        value, gradient = ad_value_and_gradient!(op, g, w, x)
        @test value ≈ dot(w, loglogistic.(x))
        @test gradient ≈ w .* logistic.(.-x)
    end
    # The logistic logarithm at zero, of either sign: `-softplus(-x)` takes the
    # softplus at the other signed zero.
    let x = [0.0, -0.0, 0.0, -0.0, 0.25], w = [1.0, 2.0, 3.0, 4.0, 5.0]
        g = fill(99.0, length(x))
        op = prepare_ad(prepare_nonallocating(weighted_loglogistic, w, x), backend, w, x; active = :x)
        @test ad_value_and_gradient!(op, g, w, x)[2] ≈ w .* logistic.(.-x) rtol = 1e-12
    end

    # Which helper calls have a twin: the ones whose method is a softplus.
    twin = RKS._vector_helper_twin
    e = GlobalRef(Base, :exp); l = GlobalRef(parentmodule(logistic), :logistic)
    @test twin(RKS._rk_log1p_of, Any[e, :x]) === RKS._vector_log1p_of
    @test twin(RKS._rk_log1p_of, Any[GlobalRef(Base, :abs), :x]) === nothing
    @test twin(RKS._rk_log_of, Any[l, :x]) === RKS._vector_log_of
    @test twin(RKS._rk_log_of, Any[e, :x]) === nothing                      # `log(exp(x))` is `x`
    @test twin(RKS._rk_log_one_plus_of, Any[1, e, :x]) === RKS._vector_log_one_plus_of
    @test twin(RKS._rk_log_one_plus_of, Any[:c, e, :x]) === nothing         # not a literal one
    @test twin(RKS._rk_log_sigmoid, Any[1, 1.0, e, :u]) === RKS._vector_log_sigmoid
    @test twin(RKS._rk_log_add_of, Any[e, :a, e, :b]) === nothing
    # With two doubles to a vector the softplus keeps its helper.
    written = Expr(:call, GlobalRef(RKS, :_rk_log1p_of), e, :x)
    @test RKS._vector_cell_forms(written, 2) === written
    @test RKS._vector_cell_forms(written, 8) == Expr(:call, GlobalRef(RKS, :_vector_log1p_of), e, :x)
    @test RKS._vectorize_cell(Expr(:block, written)) == Expr(:block, wide ? RKS._vector_cell_forms(written, 8) : written)

    for enabled in (false, true)
        with_plate_reverse(enabled) do
            for kernel in (spelled_log1p, spelled_logistic, spelled_loglogistic, spelled_sigmoid)
                x0 = [-0.2, 0.3, 40.0]; w0 = [0.5, -1.5, 2.5]
                by_x = prepare_ad(prepare(kernel), backend, x0, w0; active = :x)
                for n in (0, 7, 513)
                    x = [sin(i) * 30 for i in 1:n]; w = [1.5 * cos(i) for i in 1:n]
                    g = fill(99.0, n)
                    value, gradient = ad_value_and_gradient!(by_x, g, x, w)
                    @test value ≈ sum(log1pexp, x; init = 0.0) + sum(z -> 0.5 * abs2(z), w; init = 0.0)
                    @test gradient ≈ logistic.(x)
                end
            end
        end
    end
    # The generated plate reverse reads a twin as the method it selects.
    for kernel in (spelled_log1p, spelled_logistic, spelled_loglogistic)
        @test last(only(plate_reverse_report(prepare(kernel), 1))) == "rule"
    end
end

# `exp(-ls)` reads only the shared scalar, so each plate computes it once,
# above its row loop.
@kernel called_scale(ls::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        log1p(abs2(xi * exp(-ls)))
    end
    total::Float64 = sum(cells)
    return total
end
@kernel inline_scale(ls::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        abs2(xi * exp(-ls)) + (xi * exp(-ls))^2
    end
    total::Float64 = sum(cells)
    return total
end
# The square in `inline_scale`, summed as the package asks the compiler about it:
# each name the call reads, the row's value and the shared exponential, is a vector.
scaled_square_sum(xs) = (s = 0.0; @inbounds @simd for i in eachindex(xs[1]); s += (xs[1][i] * xs[2][i])^2; end; s)

@testset "a plate invariant's exponential is called where the cells run one at a time" begin
    # Beside a cell that calls a function (Base's `log1p`) the exponential is
    # a call, which then stands before the row loop (`_plate_invariant_exp`).
    # Beside a cell the compiler turns into vector code it stays inline.
    x = collect(range(-2.0, 2.0; length = 257)); ls = 0.3
    called, inline = prepare(called_scale), prepare(inline_scale)
    text(k) = string(code_expr(k))
    @test count("_plate_invariant_exp", text(called)) == 1
    @test !occursin("_native_exp(", text(called)) && !occursin("_native_scalar_exp(", text(called))
    pair = Tuple{NTuple{2,Vector{Float64}}}
    vectors = _vector_loop(scaled_square_sum, pair)
    @test occursin("_plate_invariant_exp", text(inline)) == !vectors
    # The loop runs over the first vector. With bounds checks forced on, the check
    # of the second can remain as a call, and the package then calls the exponential.
    # Only that may set this loop apart from the square of a single vector.
    @test vectors == _vector_loop(square_sum) || _forced_bounds_error(_loop_llvm(scaled_square_sum, pair))
    r = exp(-ls)
    @test called(ls, x) ≈ sum(xi -> log1p(abs2(xi * r)), x) rtol = 1e-14
    @test inline(ls, x) ≈ sum(xi -> 2 * abs2(xi * r), x) rtol = 1e-14
    # Its derivative is the exponential's, whichever way it is compiled.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(called, backend, ls, x; active = :ls)
    value, gradient = ad_value_and_gradient(ad, ls, x)
    # The cells are summed under `@simd`, which leaves the order of the additions
    # to the compiler. The gradient's loop is compiled separately, and on Julia
    # 1.13 with AVX-512 its sum differs from the plain call's in the last digit.
    @test value ≈ called(ls, x) rtol = 1e-14
    @test only(gradient) ≈ sum(xi -> -2 * abs2(xi * r) / (1 + abs2(xi * r)), x) rtol = 1e-12
end

# A cell reads the logarithm of a shared exponential in one arm of a lazy
# branch. The branch keeps the cells scalar, so the invariant `exp(t)` is
# called as `_plate_invariant_exp` before the stable rewrites read the body.
# `log(exp(t))` must still be `t`: the literal composition underflows to
# `-Inf` below t ≈ -745 and its reverse is `0 * Inf` (todo 0oxwj1g).
@kernel shared_log_scale(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = exp(t)
        yi > 0.0 ? log(scale) : yi
    end
    total::Float64 = sum(cells)
    return total
end

@testset "the logarithm of a plate invariant's exponential is computed stably" begin
    k = prepare(shared_log_scale)
    @test k([0.3], -800.0) == -800.0
    @test k([0.3, -0.2, 0.5], -800.0) ≈ -1600.2 rtol = 1e-15
    @test k([0.3, -0.2], 0.5) ≈ 0.3 rtol = 1e-15
    @test k(Float64[], -800.0) == 0.0
    # Without the rewrites the composition is the literal one.
    @test prepare(shared_log_scale; simplify = false)([0.3], -800.0) == -Inf
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    y = [0.3, -0.2, 0.5]
    ad = prepare_ad(k, backend, y, -800.0; active = :t)
    value, gradient = ad_value_and_gradient(ad, y, -800.0)
    @test value == k(y, -800.0)
    @test only(gradient) == 2.0
end
end
