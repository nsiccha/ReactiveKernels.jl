# FourierTools' vector chirp-z transform in `js_source` modules, run in
# Node.js against the direct Fourier sum. Develop RK and FourierTools 0.5.2
# (`dogfood`) in the environment; Node.js must be on the PATH or in
# `ENV["RK_JS_NODE"]`.
#
#     include("benchmark/czt/check_js.jl"); CZTJSChecks.check_js()
module CZTJSChecks
using ReactiveKernels, FourierTools, Test
import ReactiveKernelsJS

direct_sum(c, phase, step, n) =
    [sum(c[k] * cis((k - 1) * (phase + (j - 1) * step)) for k in eachindex(c); init = 0.0im) for j in 1:n]

# Coefficients from two real vectors, as `check_integration.jl` builds them.
@kernel transform(x::Vector{Float64}, xi::Vector{Float64}, phase::Float64, step::Float64, n::Int) = begin
    c = complex.(x, xi)
    z = czt(c, (1.0,), (1,), (n,); a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    re = real.(z)
    im_part = imag.(z)
    loss = sum(abs2.(z))
end

# A plan built in the graph and applied to complex coefficients.
@kernel reusable(template::Vector{ComplexF64}, phase::Float64, step::Float64, n::Int, c::Vector{ComplexF64}) = begin
    p = plan_czt(template, (1.0,), (1,), (n,); a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    y = p * c
end

# A helper that plans only in one branch, as an HSGP-style basis does; the
# other branch never runs the transform.
function imaginary_sum(x::Vector{Float64}, use_czt::Bool)
    if use_czt
        p = FourierTools.plan_czt(zeros(ComplexF64, 3), (1.0,), (1,), (length(x),);
            a=cis(-0.1), w=cis(0.2), src_center=(1,), dst_center=(1,))
        return imag.(p * ones(ComplexF64, 3))
    end
    return copy(x)
end
@kernel branch(x::Vector{Float64}, flag::Bool) = begin
    y = imaginary_sum(x, flag)
end

const SIZES = (0, 1, 2, 7, 11, 16)
const LENGTHS = (0, 1, 5, 13, 32)
const STEPS = (-0.43, 0.0, 0.17, 7.3)

close(a, b) = length(a) == length(b) && isapprox(a, b; atol = 5e-11, rtol = 5e-11)

function check_js()
    node = ReactiveKernelsJS.default_node()
    node === nothing && error("Node.js is needed: put `node` on the PATH or set ENV[\"RK_JS_NODE\"]")
    @testset "JavaScript CZT from two real vectors" begin
        source = ReactiveKernels.js_source(transform; have = (:x, :xi, :phase, :step, :n),
            want = (:re, :im_part, :loss), name = :czt,
            types = (; x = Vector{Float64}, xi = Vector{Float64}, phase = Float64, step = Float64, n = Int))
        cases = [(sin.(Float64.(1:m)), cos.(Float64.(1:m)), 0.7, step, n) for m in SIZES, n in LENGTHS, step in STEPS]
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, :czt, vec(cases)))
            x, xi, phase, step, n = c
            reference = direct_sum(complex.(x, xi), phase, step, n)
            @test r.error === nothing
            r.error === nothing || continue
            @test close(r.value[1], real.(reference))
            @test close(r.value[2], imag.(reference))
            @test isapprox(r.value[3], sum(abs2, reference); rtol = 1e-10, atol = 1e-10)
            @test !r.inputs_mutated
        end
        println("JavaScript source bytes: ", ncodeunits(source))
    end
    @testset "JavaScript CZT plan applied to complex coefficients" begin
        source = ReactiveKernels.js_source(reusable; have = (:template, :phase, :step, :n, :c), want = :y,
            name = :plan, types = (; template = Vector{ComplexF64}, phase = Float64, step = Float64, n = Int,
                                   c = Vector{ComplexF64}))
        cases = [(zeros(ComplexF64, m), -0.25, step, n, complex.(sin.(1.0:m), cos.(1.0:m)))
                 for m in SIZES, n in LENGTHS, step in STEPS]
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, :plan, vec(cases)))
            template, phase, step, n, coefficients = c
            @test r.error === nothing
            r.error === nothing || continue
            @test close(r.value, direct_sum(coefficients, phase, step, n))
            @test !r.inputs_mutated
        end
    end
    @testset "JavaScript CZT in one branch of a helper" begin
        native = prepare(branch; have = (:x, :flag), want = :y)
        source = ReactiveKernels.js_source(branch; have = (:x, :flag), want = :y, name = :branch,
            types = (; x = Vector{Float64}, flag = Bool))
        cases = [(collect(1.0:m), flag) for m in (0, 1, 4, 9) for flag in (true, false)]
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, :branch, cases))
            @test r.error === nothing
            r.error === nothing || continue
            expected = c[2] ? imag.(direct_sum(ones(ComplexF64, 3), 0.1, 0.2, length(c[1]))) : c[1]
            @test close(r.value, expected)
            @test close(r.value, native(c...))
        end
    end
    @testset "JavaScript CZT with the plan prepared from bound data" begin
        for (m, n, step) in ((7, 13, -0.43), (0, 3, 0.2), (5, 0, 0.17), (11, 32, 0.0))
            bound = (; template = zeros(ComplexF64, m), phase = 0.7, step, n)
            apply = prepare(reusable; want = :y, bound)
            source = ReactiveKernels.js_source(apply; name = :bound, types = (; c = Vector{ComplexF64}))
            coefficients = [complex.(sin.(1.0:m), cos.(1.0:m)), complex.(cos.(1.0:m), 1.0)]
            for (c, r) in zip(coefficients, ReactiveKernels.js_run(source, :bound, [(c,) for c in coefficients]))
                @test r.error === nothing
                r.error === nothing || continue
                @test close(r.value, direct_sum(c, bound.phase, step, n))
                @test close(r.value, apply(c))
            end
        end
    end
end
end
