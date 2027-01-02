# Keep what the first gradient of a process compiles, of this package and of the core, in the
# package image. Without it every process compiles it again: for the gradient of `sum(x .* x)`
# 48 s on Julia 1.10 and 141 s on Julia 1.12, and with it 1.0 s and 1.5 s. The kernels have a
# loop with an earlier entry, a matrix product, a gather, a plate and a branch.
#
# Compiling this package takes two to three minutes with the workload. Who changes the package
# all the time can leave it out with the preference `precompile_workload = false`.
using ReactiveKernels: @setup_workload, @compile_workload

# Julia drops stored code once a package that is loaded later adds a method that fits a call in it whose types are not
# known, and with it all stored code that calls it. Enzyme brings such methods for `cat`, `convert`, `IteratorSize`,
# `union!` and others. So this package
# - calls `write_call!` and `written!` through `Base.inferencebarrier`. Nearly all functions here call each other through
#   these two. With a plain call one new method dropped all of them, and now it drops those around its own place;
# - has loops of its own for `any`, `all` and `findall`, which most functions here call;
# - joins lists as `Any[a, b...]` instead of `Any[a; b]`, and gives lists and fields a known type, where much calls it.
# Part 7 of `test/checks.jl` counts what loading Enzyme drops.

module Workload
using ReactiveKernels
end

@setup_workload begin
    series = :(_precompile_series(y::Vector{Float64}, a::Float64, s::Float64) = begin
        lp::Float64 = begin
            t = 0.0
            for i in 2:length(y)
                r = (y[i] - a * y[i - 1]) / s
                t += -r^2 / 2 - log(s)
            end
            t
        end
        return lp
    end)
    regression = :(_precompile_groups(X::Matrix{Float64}, g::Vector{Int}, y::Vector{Float64},
            b::Vector{Float64}, u::Vector{Float64}, s::Float64) = begin
        mu = X * b .+ u[g]
        terms = plate(mu, y, s) do m, v, sigma
            z = (v - m) / sigma
            term::Float64 = z > 0 ? -0.5 * z * z - log(sigma) : -abs(z) - log(sigma)
            term
        end
        lp::Float64 = sum(terms) - 0.5 * sum(abs2, u) - sum(b .* b)
        return lp
    end)
    @compile_workload begin
        for (definition, active, values) in (
                (series, (:a, :s), ([1.0, 2.0, 1.5], 0.5, 1.0)),
                (regression, (:b, :u, :s), ([1.0 0.5; 1.0 -0.5; 1.0 1.5], [1, 2, 1], [0.2, -0.3, 0.9], [0.1, 0.2], [0.3, -0.1], 1.5)))
            kernel = ReactiveKernels._kernel_eval_definition(Workload, definition)
            gradient = Base.invokelatest(gradient_kernel, kernel; active, want = :lp)
            Base.invokelatest(Base.invokelatest(ReactiveKernels.prepare, gradient), values...)
        end
    end
end
