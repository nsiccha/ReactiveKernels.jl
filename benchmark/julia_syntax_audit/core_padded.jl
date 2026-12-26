# Broadcasts of a ragged plate cell against an unpadded array in `jax_source`:
# Julia's broadcast length along an axis is the longer operand's when the other
# has length one. Each case compares the native value with the JAX module's.
#
#   RK_JAX_PYTHON=kb-jax-python julia --project=<env> benchmark/julia_syntax_audit/core_padded.jl
using ReactiveKernels, LinearAlgebra
using Test  # the JAX test helper reports a missing interpreter through it
# The fleet's CPU build of JAX, unless the caller names another interpreter.
haskey(ENV, "RK_JAX_PYTHON") || (ENV["RK_JAX_PYTHON"] = "kb-jax-python")
include(joinpath(pkgdir(ReactiveKernels), "packages", "ReactiveKernelsJAX", "test", "jax_python.jl"))

@kernel padded_row_minus_matrix(a::Float64, X::Vector{Vector{Float64}}, M::Matrix{Float64}) = begin
    lp = plate(X, Ref(M)) do xr, Ms
        x = vcat(a, xr)
        sum((x .- Ms) .^ 2)
    end
    total = sum(lp)
    return total
end

@kernel padded_row_times_vector(a::Float64, X::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    lp = plate(X, Ref(w)) do xr, ws
        x = vcat(a, xr)
        sum(x .* ws)
    end
    total = sum(lp)
    return total
end

@kernel padded_row_plus_row(X::Vector{Vector{Float64}}, Z::Vector{Vector{Float64}}) = begin
    lp = plate(X, Z) do xr, zr
        sum(xr .+ zr)
    end
    total = sum(lp)
    return total
end

const M = [0.1 0.2; 0.3 0.4; 0.5 0.6]
const CASES = Any[
    ("row of 3 against a 3x2 matrix", padded_row_minus_matrix, (:a, :X, :M),
        (0.7, [[1.0, 2.0], [3.0, 4.0]], M)),
    ("row of 1 against a 3x2 matrix", padded_row_minus_matrix, (:a, :X, :M),
        (0.7, [[1.0, 2.0], Float64[]], M)),
    ("row of 3 times a 3-vector", padded_row_times_vector, (:a, :X, :w),
        (0.7, [[1.0, 2.0], [3.0, 4.0]], [0.5, -1.0, 2.0])),
    ("row of 1 times a 3-vector", padded_row_times_vector, (:a, :X, :w),
        (0.7, [[1.0, 2.0], Float64[]], [0.5, -1.0, 2.0])),
    ("row of 2 times a 3-vector (Julia: DimensionMismatch)", padded_row_times_vector, (:a, :X, :w),
        (0.7, [[1.0, 2.0], [3.0]], [0.5, -1.0, 2.0])),
    ("rows of equal lengths", padded_row_plus_row, (:X, :Z),
        ([[1.0, 2.0], [3.0]], [[0.5, 0.25], [4.0]])),
    ("a row of 1 against a row of 2", padded_row_plus_row, (:X, :Z),
        ([[1.0, 2.0], [3.0]], [[0.5, 0.25], [4.0, 5.0]])),
    ("a row of 2 against a row of 3 (Julia: DimensionMismatch)", padded_row_plus_row, (:X, :Z),
        ([[1.0, 2.0], [3.0, 1.0]], [[0.5, 0.25], [4.0, 5.0, 6.0]])),
]

_short(e) = first(replace(sprint(showerror, e), '\n' => ' '), 220)

for (label, spec, have, args) in CASES
    native = try
        string(Base.invokelatest(spec, map(deepcopy, args)...))
    catch e
        string(nameof(typeof(e)), ": ", _short(e))
    end
    jax = try
        src = Base.invokelatest(jax_source, spec; have, want = :total)
        if rk_jax_available()
            # The first argument is the jitted one; the rest are closed over.
            string(rk_jax_evaluate(src, "kernel", args).value)
        else
            "emitted, not run (RK_JAX_PYTHON names no interpreter)"
        end
    catch e
        string(nameof(typeof(e)), ": ", _short(e))
    end
    println(native == jax ? "same       " : "CHECK      ", label, "\n    native: ", native, "\n    jax:    ", jax)
end
