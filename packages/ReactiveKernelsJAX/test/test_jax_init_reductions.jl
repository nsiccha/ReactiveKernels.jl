# `sum`, `prod`, `maximum` and `minimum` with `init`, over an array, a generator and a tuple
# (snag `reductions-with-c8f3739b`). Native Julia is the reference.
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module InitReductions
using ReactiveKernels
const CASES = NamedTuple[]
const ENTRIES = [0.3, -1.7, 2.6]
# Each program over entries and over none, with `v` as an argument and as data, which
# `prepare_data` reads in NumPy.
macro case(name, ex, lengths = (3, 0), grad = true)
    esc(quote
        k = @kernel $(gensym(:init))(a::Float64, v::Vector{Float64}) = begin
            total = $ex
            return total
        end
        for n in $lengths, data in ((), (:v,))
            push!(CASES, (; name = $name * ", $n entries" * (isempty(data) ? "" : ", v is data"), kernel = k,
                          args = (0.7, ENTRIES[1:n]), have = (:a, :v), data, want = :total, grad = $grad))
        end
    end)
end
# The forms of the snag.
@case "sum(abs, v)" sum(abs, v; init = a)
@case "sum(v)" sum(v; init = a)
@case "prod(abs, v)" prod(abs, v; init = a)
@case "prod(v)" prod(v; init = a)
@case "maximum(abs, v)" maximum(abs, v; init = a)
@case "maximum(v)" maximum(v; init = a)
@case "minimum(abs, v)" minimum(abs, v; init = a)
@case "minimum(v)" minimum(v; init = a)
@case "sum, generator" sum(abs(x) for x in v; init = a)
@case "prod, generator" prod(abs(x) for x in v; init = a)
@case "maximum, generator" maximum(abs(x) for x in v; init = a)
@case "minimum, generator" minimum(abs(x) for x in v; init = a)
# `init` decides the value, and gets the derivative.
@case "init is the largest" a * maximum(v; init = 5a)
@case "init is the smallest" a * minimum(abs, v; init = a / 7)
@case "infinite init" a + max(maximum(v; init = -Inf), -9.0) + min(minimum(abs, v; init = Inf), 9.0)
@case "whole init" a * maximum(v; init = 0) + minimum(v; init = 1)
@case "closure" maximum(x -> a * x * x, v; init = 0.1)
@case "of a broadcast" maximum(a .* v .+ 1.0; init = 0.5) + minimum(a .* v; init = 0.5)
@case "of a mask" a * maximum(v .> 1.0; init = false) + minimum(v .> -5.0; init = 1.5)
@case "of whole numbers" a * maximum(floor.(Int, v); init = -Inf < a ? 1 : 0)
@case "NaN init" isnan(maximum(v; init = a / 0.0 * 0.0)) ? a : 2a (3, 0) false
@case "a number" maximum(a; init = 0.5) + minimum(abs, a; init = 0.5) (3,)
@case "a tuple" maximum((a, v[1], 2.0); init = 0.5) + a * minimum(abs, (a, v[2]); init = 0.9) (3,)
@case "in a branch" (a > 1.0 ? maximum(v; init = a) : 2a * minimum(v; init = a))
@case "comma" maximum(abs, v, init = a) + sum(v, init = a)

# The type that `init` and the entries give together.
macro typed(name, V, values, ex, inputs = :(($values, $values[1:0, ntuple(_ -> :, ndims($values) - 1)...])))
    esc(quote
        k = @kernel $(gensym(:typed))(a::Float64, v::$V) = begin
            total = $ex
            return total
        end
        for w in $inputs, data in ((), (:v,))
            push!(CASES, (; name = $name * ", $(length(w)) entries" * (isempty(data) ? "" : ", v is data"), kernel = k,
                          args = (0.7, w), have = (:a, :v), data, want = :total, grad = true))
        end
    end)
end
@typed "integers from a float" Vector{Int} [3, -4] a * max(maximum(v; init = -2.5), -7.25) + minimum(abs, v; init = 3.5)
@typed "integers from -Inf" Vector{Int} [3, -4] (maximum(v; init = -Inf) < -1e300 ? a : 2a)
@typed "integers from an integer" Vector{Int} [3, -4] a * maximum(abs, v; init = 1) + minimum(v; init = 1)
@typed "singles from a double" Vector{Float32} Float32[0.1, 0.2] a * maximum(v; init = 0.05) + minimum(v; init = 0.15)
@typed "Booleans" Vector{Bool} [true, false] a * maximum(v; init = 0.5) + minimum(v; init = 0.5)
@typed "small integers" Vector{UInt8} UInt8[200, 3] a * maximum(v; init = -1) + minimum(n for n in v; init = -7)
@typed "unsigned from a literal" Vector{UInt64} UInt64[7, 3] a * maximum(v; init = 5) + minimum(n for n in v; init = 5)
# Where an entry and `init` have no common value, Julia throws, and only for the entries it reads.
@typed "no unsigned entry" Vector{Int} [-1, 4] a * maximum(v; init = UInt64(1)) ([-1, 4],)
@typed "no unsigned entry, generator" Vector{Int} [-1, 4] a * maximum(n for n in v; init = UInt64(1)) ([-1, 4],)
@typed "a filtered entry" Vector{Int} [-1, 4] a * maximum(n for n in v if n > 0; init = UInt64(1)) ([-1, 4],)
@typed "no unsigned init" Vector{UInt64} UInt64[7, 3] a * maximum(v; init = -1) (UInt64[7, 3],)
@typed "a matrix" Matrix{Float64} [1.0 -2.0; 3.0 0.5] a * maximum(v; init = 0.25)
# Rows of different lengths, one without entries.
const ROWS = [[0.3, -1.7, 2.6], Float64[], [-4.0], [0.2, 0.1]]
@kernel ragged(a::Float64, rows::Vector{Vector{Float64}}) = begin
    parts = plate(rows, Ref(a)) do row, x
        maximum(row; init = -x) + 10x * minimum(abs, row; init = x) + maximum(r -> r * x, row; init = -3) +
            minimum(abs(r) for r in row; init = 5x)
    end
    total = sum(parts)
end
@kernel ragged_integers(a::Float64, rows::Vector{Vector{Int}}) = begin
    parts = plate(rows, Ref(a)) do row, x
        x * max(maximum(row; init = -Inf), -9.0) + minimum(row; init = 2)
    end
    total = sum(parts)
end
const INTEGER_ROWS = [[3, -4], Int[], [7]]
# The slope of `sqrt` at 0 is infinite: a shorter row must not be read as zeros past its end.
@kernel ragged_roots(a::Float64, rows::Vector{Vector{Float64}}) = begin
    parts = plate(rows, Ref(a)) do row, x
        maximum(r -> sqrt(r * x), row; init = 0.1) + minimum(r -> sqrt(r * x), row; init = 10)
    end
    total = sum(parts)
end
end

@testset "reductions with init" begin
    rk_jax_test_cases(InitReductions.CASES)
end

@testset "rows of different lengths, $layout" for layout in (:padded, :chains, :groups)
    for (spec, rows) in ((InitReductions.ragged, InitReductions.ROWS),
                         (InitReductions.ragged, [Float64[], Float64[]]),
                         (InitReductions.ragged_integers, InitReductions.INTEGER_ROWS),
                         (InitReductions.ragged_roots, [[1.0, 3.0, 2.0], [2.0], [4.0, 0.5]]))
        have = (:a, :rows)
        native = prepare(spec; have, want = :total)
        source = jax_source(spec; have, want = :total, data = (:rows,), plate_layout = layout)
        rk_jax_available() || (@test_skip "RK_JAX_PYTHON not set"; continue)
        r = rk_jax_evaluate(source, "kernel", (0.7, rows); prepare = true, grad = true)
        @test r.value ≈ native(0.7, rows) rtol = 1e-12
        @test r.grad ≈ (native(0.7 + 1e-6, rows) - native(0.7 - 1e-6, rows)) / 2e-6 rtol = 1e-6
    end
end

@testset "one reduction, whatever the length" begin
    k = InitReductions.CASES[findfirst(c -> startswith(c.name, "maximum(abs, v)"), InitReductions.CASES)].kernel
    text = string(jax_source(k; have = (:a, :v), want = :total))
    @test count("jnp.max(", text) == 1 && !occursin("for ", text) && !occursin("lax.scan(", text)
end
