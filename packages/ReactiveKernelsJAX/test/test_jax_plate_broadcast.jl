using ReactiveKernels, Test
include(joinpath(@__DIR__, "jax_python.jl"))

@kernel jax_broadcast_plate(a, b) = begin
    cells = plate(a, b) do x, y
        x * y
    end
    total = sum(cells)
    return total
end

@kernel jax_broadcast_records(a::Vector{Float64}, b::Vector{Float64}) = begin
    records = plate(a) do x
        (x, 2x)
    end
    cells = plate(records, b) do pair, y
        pair[1] * y + pair[2]
    end
    total = sum(cells)
    return total
end

@kernel jax_broadcast_scan(a::Vector{Float64}, indices::Vector{Int}) = begin
    cells = plate(a, indices) do x, i
        x * i
    end
    path = scan(indices, Ref(cells); init = 0.0) do acc, i, values
        next = acc + values[i]
        (next, next)
    end
    total = sum(path)
    return total
end

@kernel jax_broadcast_guard(a::Vector{Float64}, b::Vector{Float64}) = begin
    cells = plate(a, b) do x, y
        x > 0 ? log(x) * y : 0.0
    end
    total = sum(cells)
    return total
end

@kernel jax_broadcast_empty(a::Vector{Float64}, b::Vector{Float64}, storage::Vector{Float64}) = begin
    cells = plate(a, b, Ref(storage)) do x, y, data
        x + y + data[1]
    end
    total = sum(cells)
    return total
end

# A cell whose scan has the same steps in every cell and returns a tuple per
# step: the plate's value is the tuple of its stacked columns (snag
# jax-plate-cell-s-d6e3da93).
@kernel jax_plate_scan_steps(a::Vector{Float64}, z::Vector{Float64}, idx::Vector{Int}) = begin
    paths = plate(a, Ref(z)) do x, steps
        scan(steps; init = 0.0) do level, e
            next = level + x * e
            (next, (next, -0.5 * e^2))
        end
    end
    totals = plate(paths, idx) do path, k
        densities = plate(path) do step
            step[2]
        end
        path[k][1] + sum(densities)
    end
    total = sum(totals)
    return total
end

@testset "JAX plates use the broadcast domain of their mapped operands" begin
    have = (:a, :b)
    native = prepare(jax_broadcast_plate; have, want = :total)
    vector = jax_source(jax_broadcast_plate; have, want = :total,
                        types = (a = Vector{Float64}, b = Vector{Float64}))
    matrix = jax_source(jax_broadcast_plate; have, want = :total,
                        types = (a = Matrix{Float64}, b = Matrix{Float64}))
    if rk_jax_available()
        for n in (0, 1, 3, 19)
            v = collect(range(0.2; step = 0.03, length = n))
            for (a, b) in (([1.4], v), (v, [1.4]), (v, v))
                result = rk_jax_evaluate(vector, :kernel, (a, b); grad = true)
                @test result.value ≈ native(a, b) atol = 1e-12
                @test result.grad ≈ rk_fd_gradient(x -> native(x, b), a) atol = 1e-8
            end
            # Each mapped axis follows broadcasting; cell dimensions remain
            # separate from those axes.
            a, b = fill(1.4, 1, 2), reshape(v, n, 1)
            result = rk_jax_evaluate(matrix, :kernel, (a, b); grad = true)
            @test result.value ≈ native(a, b) atol = 1e-12
            @test only(result.grad) ≈ fill(sum(v), 2) atol = 1e-12
        end
        @test_throws DimensionMismatch native(ones(2), ones(3))
        @test_throws Exception rk_jax_evaluate(vector, :kernel, (ones(2), ones(3)))
    else
        @test_skip false
    end
end

@testset "singleton plate records and indexed scan reads" begin
    for (model, have) in ((jax_broadcast_records, (:a, :b)),
                           (jax_broadcast_scan, (:a, :indices)))
        native = prepare(model; have, want = :total)
        source = jax_source(model; have, want = :total)
        if rk_jax_available()
            for n in (0, 3, 19)
                b = model === jax_broadcast_scan ? collect(1:n) : Float64.(1:n)
                actual = rk_jax_evaluate(source, :kernel, ([1.4], b); grad = true)
                @test actual.value ≈ native([1.4], b) atol = 1e-12
                # Both models are linear in a: the native unit input gives
                # the slope without finite-difference cancellation.
                @test actual.grad == [native([1.0], b)]
            end
        else
            @test_skip false
        end
    end
end

@testset "singleton broadcasts preserve inactive and empty cells" begin
    if rk_jax_available()
        guarded = jax_source(jax_broadcast_guard; have = (:a, :b), want = :total)
        result = rk_jax_evaluate(guarded, :kernel, ([-1.0], ones(7)); grad = true)
        @test result.value === 0.0
        @test result.grad == [0.0]
        empty = jax_source(jax_broadcast_empty; have = (:a, :b, :storage), want = :total)
        @test rk_jax_evaluate(empty, :kernel, ([1.4], Float64[], Float64[])).value === 0.0
    else
        @test_skip false
    end
end

@testset "a plate of scans with tuple steps and the same steps in every cell" begin
    have = (:a, :z, :idx)
    native = prepare(jax_plate_scan_steps; have, want = :total)
    source = jax_source(jax_plate_scan_steps; have, want = :total)
    # The plate's row lengths are its first column's stored size.
    @test occursin(r"plate_lengths\w* = jnp\.full\(\(plate_value\w*\[0\]\.shape\[0\],\), plate_value\w*\[0\]\.shape\[1\]\)",
                   string(source))
    if rk_jax_available()
        z = [0.1, -0.4, 0.7, 0.2]
        for (a, idx) in (([0.3, -0.2, 0.5], [1, 4, 2]), ([1.4], [3]), (Float64[], Int[]))
            result = rk_jax_evaluate(source, :kernel, (a, z, idx); grad = true)
            @test result.value ≈ native(a, z, idx) atol = 1e-12
            @test result.grad ≈ rk_fd_gradient(x -> native(x, z, idx), a) atol = 1e-8
        end
    else
        @test_skip false
    end
end
