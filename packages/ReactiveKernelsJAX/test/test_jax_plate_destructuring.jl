module JAXPlateDestructuringTests
using ReactiveKernels, LinearAlgebra, Test, Enzyme
include("jax_python.jl")

# A nested kernel unpacks both a record and a helper's result. Each vector
# can have a different length, including zero. Adding x would turn any
# padding accidentally included in the sum into an extra contribution.
@traceable components(x, counts, left, right) = (x .+ left, sum(counts) - x * sum(right))
@kernel function score(x, row)
    (counts, left, right) = row
    (shifted, offset) = components(x, counts, left, right)
    value = sum(shifted) + offset
    return value
end

@kernel function scored(x::Float64, rows)
    values = plate(rows, x) do row, s
        score(s, row)
    end
    total = sum(values)
    return total
end

@kernel function prepared_score(x::Float64, rows)
    values = plate(rows) do row
        score(2.0, row)
    end
    subtotal = sum(values)
    total = x * subtotal
    return total
end

@traceable endpoints(s, t) = (; lo = s - t, hi = s + t)
@kernel function named(x::Float64, ts::Vector{Float64})
    values = plate(ts, x) do t, s
        (lo, hi) = endpoints(s, t)
        (a,) = (hi, lo)
        a * lo
    end
    total = sum(values)
    return total
end

@kernel function picked(x::Float64, rows::Vector{Vector{Float64}})
    values = plate(rows, x) do row, s
        (a, b) = row
        a * s + b
    end
    total = sum(values)
    return total
end

@kernel function factored(x::Float64, ts::Vector{Float64}, A::Matrix{Float64})
    values = plate(ts, x, Ref(A)) do t, s, M
        (Q, R) = qr((s + t) .* M)
        sum(Matrix(Q) * R)
    end
    total = sum(values)
    return total
end

@testset "JAX plate cells unpack records and call results" begin
    rows = [([2, 3], [4.0, 2.0], [1.0]), (Int[], Float64[], [3.0, 4.0]),
            ([5], [2.5], Float64[])]
    larger = repeat([rows; [([4, 1, 3], [1.0, 5.0, -3.0], [9.0])]], 4)
    for spec in (scored, prepared_score)
        have = (:x, :rows)
        native = prepare(spec; have, want = :total)
        source(rs) = jax_source(spec; have, data = (; rows = rs), want = :total)
        src = source(rows)
        @test src.text == source(larger).text
        if spec === scored
            @test occursin("jax.vmap(values_cell", src.text)
        else
            @test haskey(src.prepared, :subtotal)
        end
        if !rk_jax_available()
            @test_skip rk_jax_available()
            continue
        end
        for (x, rs) in ((0.4, rows), (-0.75, larger), (2.0, empty(rows)))
            got = rk_jax_evaluate(src, :kernel, (x, rs); prepare = :arguments, grad = :joint)
            @test got.value ≈ native(x, rs)
            @test got.joint_value ≈ got.value
            derivative = Enzyme.autodiff(Reverse, native, Active, Active(x), Const(rs))[1][1]
            @test got.grad ≈ derivative
        end
    end
end

@testset "JAX plate cells read one or more positions" begin
    x, ts = 0.4, [1.0, 2.0, 3.0]
    A = [1.0 2.0; 3.0 1.0; 5.0 0.0]
    rows = [[1.0, 2.0, 8.0], [4.0, -1.0]]
    # Multiplying the reduced QR factors reconstructs each scaled input.
    for (spec, data, expected, slope) in (
            (named, (; ts), sum(t -> (x + t) * (x - t), ts), 2 * x * length(ts)),
            (picked, (; rows), sum(r -> r[1] * x + r[2], rows), sum(first, rows)),
            (factored, (; ts, A), sum(ts .+ x) * sum(A), length(ts) * sum(A)))
        have = (:x, keys(data)...)
        src = jax_source(spec; have, want = :total, data)
        if !rk_jax_available()
            @test_skip rk_jax_available()
            continue
        end
        got = rk_jax_evaluate(src, :kernel, (x, data...); prepare = :arguments, grad = true)
        @test got.value ≈ expected
        @test got.grad ≈ slope
        if spec === picked
            @test_throws "not enough elements" rk_jax_evaluate(src, :kernel, (x, [[1.0], rows[1]]);
                                                                prepare = :arguments)
        end
    end
end
end
