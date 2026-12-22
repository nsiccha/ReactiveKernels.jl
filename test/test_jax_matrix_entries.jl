using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# `A[i] = v` of a matrix writes the entry that `i` counts to through the
# matrix's columns, and `sum(f, A; dims)` reduces `f.(A)`.
module MatrixEntries
using ReactiveKernels
@traceable function first_column(a, x)
    out = zeros(length(x), 2)
    for i in 1:length(x)
        out[i] = a * x[i]
    end
    out
end
# Entries of both columns, each read again by the next step.
@traceable function every_entry(a, x)
    out = ones(length(x), 2)
    for i in 1:2 * length(x)
        out[i] = a * i + (i > 1 ? out[i - 1] : 0.0)
        out[i] += a
    end
    out
end
@traceable function three_axes(a, x)
    out = zeros(length(x), 2, 3)
    for i in 1:length(x)
        out[4i] = a * x[i]
    end
    vec(sum(out; dims = 3))
end
@traceable function a_range(a, x)
    out = zeros(3, 2)
    out[2:5] = a .* x[1:4]
    out
end
@traceable column_squares(a, m) = vec(sum(abs2, a .* m; dims = 1))
@traceable function chosen(a, x)
    out = zeros(3, 2)
    out[[2, 5]] = a .* x[1:2]
    out
end
end
weights(n) = cos.(1:n)
@kernel function matrix_entries(a::Float64, x::Vector{Float64}, w2::Vector{Float64})
    first_column = sum(vec(MatrixEntries.first_column(a, x)) .* w2)
    every_entry = sum(vec(MatrixEntries.every_entry(a, x)) .* w2)
    three_axes = sum(vec(MatrixEntries.three_axes(a, x)) .* w2)
    return first_column, every_entry, three_axes
end
@kernel function matrix_range(a::Float64, x::Vector{Float64}, w::Vector{Float64})
    total = sum(vec(MatrixEntries.a_range(a, x)) .* w)
    return total
end
@kernel function matrix_chosen(a::Float64, x::Vector{Float64})
    total = sum(MatrixEntries.chosen(a, x))
    return total
end
@kernel function mapped_reductions(a::Float64, m::Matrix{Float64}, u::Vector{Float64}, v::Vector{Float64})
    squares = sum(vec(sum(abs2, a .* m; dims = 1)) .* u)
    shifted = sum(vec(sum(z -> exp(a * z), m; dims = 2)) .* v)
    largest = sum(vec(maximum(abs, a .* m; dims = 1)) .* u)
    helper = sum(MatrixEntries.column_squares(a, m) .* u)
    return squares, shifted, largest, helper
end

@testset "jax_source: one index into a matrix, and reductions of f.(A) over dims" begin
    x = [0.7, -0.4, 1.3, 0.6]
    m = [0.3 -1.2 0.8; 0.5 0.9 -0.7]
    cases = [
        [(matrix_entries, want, (0.8, x[1:n], weights(2n)))
         for want in (:first_column, :every_entry, :three_axes) for n in (1, 3, 4)]...,
        (matrix_range, :total, (0.8, x, weights(6))),
        [(mapped_reductions, want, (0.8, m, weights(3), weights(2)))
         for want in (:squares, :shifted, :largest, :helper)]...,
    ]
    # The native reductions agree with plain Julia.
    a, u, v = 0.8, weights(3), weights(2)
    plain = (squares = sum(vec(sum((a .* m) .^ 2; dims = 1)) .* u),
             shifted = sum(vec(sum(exp.(a .* m); dims = 2)) .* v),
             largest = sum(vec(maximum(abs.(a .* m); dims = 1)) .* u))
    for want in keys(plain)
        @test prepare(mapped_reductions; have = (:a, :m, :u, :v), want)(a, m, u, v) ≈ plain[want] rtol = 1e-14
    end
    for (spec, want, args) in cases
        have = spec === matrix_entries ? (:a, :x, :w2) : spec === matrix_range ? (:a, :x, :w) : (:a, :m, :u, :v)
        native = prepare(spec; have, want)
        derivative = (native(args[1] + 1e-6, args[2:end]...) - native(args[1] - 1e-6, args[2:end]...)) / 2e-6
        src = jax_source(spec; have, want)
        if !rk_jax_available()
            @info "RK_JAX_PYTHON is not set: matrix-entry JAX parity skipped" maxlog = 1
            @test_skip false
            continue
        end
        jax = rk_jax_evaluate(src, :kernel, args; grad = true)
        @test jax.value ≈ native(args...) rtol = 1e-13
        @test only(jax.grad) ≈ derivative rtol = 1e-7
    end
    refusal = try
        jax_source(matrix_chosen; have = (:a, :x), want = :total)
    catch e
        e
    end
    @test refusal isa ReactiveKernels.JAXEmissionError
    @test occursin("out[[2, 5]]", sprint(showerror, refusal))
end
