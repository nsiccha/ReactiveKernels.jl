module JAXShortRowTests
using ReactiveKernels, Test
include("jax_python.jl")

const Rows = Vector{Vector{Float64}}
const unequal = [[1.0, 2.0, 3.0], [2.5], [0.4, 1.7]]
const mixed = [Float64[], [1.0, 2.0, 0.5], [2.5], Float64[], [1.5, 0.7, 0.9, 1.1], Float64[]]
const empty_rows = [Float64[], Float64[]]

@kernel function integer_start(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = 0, include_init = true) do s, p, q
            n = s + p * q
            (n, n)
        end
        sum(1.0 ./ (h .+ a))
    end
    total = sum(z)
    return total
end

@kernel function separate_output(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = 1) do s, p, q
            n = s * p / q
            (n, sqrt(n))
        end
        sum(a ./ h)
    end
    total = sum(z)
    return total
end

@kernel function single_precision(x::Float64, b::Vector{Vector{Float32}})
    z = plate(b, Ref(x)) do y, a
        h = scan(y; init = 1.0f0) do s, p
            n = s + p
            (n, n * p)
        end
        sum(a ./ h)
    end
    total = sum(z)
    return total
end

@kernel function slices(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = a, include_init = true) do s, p, q
            n = s * 0.5 + abs(p) * q
            (n, exp(-n) + q)
        end
        sum(a ./ h[2:end]) + 2.0 * sum(a ./ h[1:end-1])
    end
    total = sum(z)
    return total
end

@kernel function differences(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = a) do s, p, q
            n = s * 0.5 + abs(p) * q
            (n, exp(-n) + q)
        end
        d = diff(h)
        sum(d ./ (2.0 .+ d))
    end
    total = sum(z)
    return total
end

@kernel function positions(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = a) do s, p, q
            n = s * 0.5 + abs(p) * q
            (n, exp(-n) + q)
        end
        isempty(h) ? a : a * argmax(h) + h[argmin(h)] + y[argmax(h)]
    end
    total = sum(z)
    return total
end

@kernel function guarded_minimum(x::Float64, b::Rows)
    z = plate(b, Ref(x)) do y, a
        h = scan(y, Ref(a); init = a) do s, p, q
            n = s * 0.5 + abs(p) * q
            (n, exp(-n) + q)
        end
        isempty(h) ? a : maximum(abs, h) - minimum(abs, y .- h)
    end
    total = sum(z)
    return total
end

@testset "JAX scans of unequal and empty rows" begin
    jobs, expected = NamedTuple[], Tuple{Float64,Float64}[]
    for (kernel, inputs, layouts) in (
            (integer_start, (unequal, mixed, empty_rows), (:chains, :padded, :groups)),
            (separate_output, (unequal, mixed, empty_rows), (:chains, :padded, :groups)),
            (single_precision, (Vector{Vector{Float32}}([[1, 2, 3], [2], [], [4, 1]]),), (:chains, :padded, :groups)),
            (slices, (unequal, mixed, empty_rows), (:chains,)),
            (differences, (mixed, empty_rows), (:chains,)),
            (positions, (unequal, mixed, empty_rows), (:chains,)),
            (guarded_minimum, (empty_rows, unequal), (:chains, :padded, :groups)))
        f = prepare(kernel; have = (:x, :b), want = :total)
        for layout in layouts
            src = jax_source(kernel; have = (:x, :b), data = (:b,), want = :total, plate_layout = layout)
            for b in inputs
                x = 0.7
                push!(jobs, (; src, args = Any[x, b], grad = true, prepare = true, way = "jit"))
                push!(expected, (f(x, b), only(rk_fd_gradient(v -> f(v[1], b), [x]))))
            end
        end
    end
    if rk_jax_available()
        got = rk_jax_evaluate_cases(jobs)
        @testset "case $i" for (i, result) in enumerate(got)
            value, slope = expected[i]
            @test haskey(result, :value) && isapprox(result.value, value; rtol = 1e-12)
            @test haskey(result, :grad) && isapprox(only(result.grad), slope; rtol = 1e-5, atol = 1e-6)
        end
    end
end
end
