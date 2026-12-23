module JAXZeroPredicateTests
using ReactiveKernels, Test
include("jax_python.jl")

@kernel zero_predicates(x) = begin
    all_zero = all(iszero, x)
    no_zero = all(!iszero, x)
    some_zero = any(iszero, x)
    some_nonzero = any(!iszero, x)
    return all_zero, no_zero, some_zero, some_nonzero
end
@kernel guarded(a::Float64, x::Vector{Float64}) = begin
    total = all(!iszero, x) ? a * sum(x) : a * a
    return total
end
@kernel guarded_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    values = plate(rows) do row
        all(!iszero, row) ? a * sum(row) : a * a
    end
    total = sum(values)
    return total
end
# Snag jax-source-write-0126813f: `zero.(x)` was `jnp.vectorize(_zero)(x)`,
# a second module-level function, where `zero(x)` was `jnp.zeros_like(x)`.
@kernel cleared_sum(x, shift, adds) = begin
    cleared = zero.(shift)
    added = ifelse.(adds, x .- shift, zero.(shift))
end
@kernel array_expressions(x) = begin
    zeros_ = zero.(x)
    ones_ = one.(x)
    units = oneunit.(x)
    inverse = inv.(x)
    floats = float.(x)
    are_zero = iszero.(x)
    are_one = isone.(x)
    radians = deg2rad.(x)
    degrees = rad2deg.(x)
end
@kernel complex_fills(x::Vector{Float64}) = begin
    z = complex.(x, x)
    total = sum(real.(zero.(z) .+ one.(z) .+ inv.(z)))
    return total
end
@kernel expression_cells(a::Float64, rows::Vector{Vector{Float64}}) = begin
    values = plate(rows, Ref(a)) do row, s
        sum(inv.(s .* row) .+ zero.(row) .+ 2 .* one.(row) .+ isone.(row)) * s
    end
    total = sum(values)
    return total
end
@kernel prepared_expressions(a::Float64, x::Vector{Float64}, k::Vector{Int}) = begin
    listed = [i + 0.5 for i in k]
    w = zero.(x) .+ one.(k) .+ inv.(x) .+ iszero.(k) .+ float.(k) .+ inv.(listed) .+
        isone.(k .- 1) .* rad2deg.(2 .* x) .+ deg2rad.(x)
    total = a * sum(w)
    return total
end
throwing_predicate(x) = x == 0 ? false : error("predicate visited")
@kernel unsupported(x::Vector{Float64}) = begin
    value = all(throwing_predicate, x)
    return value
end

@testset "JAX zero-predicate reductions" begin
    wants = (:all_zero, :no_zero, :some_zero, :some_nonzero)
    inputs = (0.0, -0.0, 0.7, Inf, NaN, Float64[], [0.0, -0.0],
              [0.7, Inf, NaN], [0.7, -0.0], zeros(0, 2),
              [0.0 0.0; -0.0 0.0], [0.7 1.3; 2.1 4.0],
              Int[], [0, 2], Bool[], [false, true])
    sources = Dict(T => jax_source(zero_predicates; have=(:x,), want=wants,
                                   types=(x=T,)) for T in unique(typeof.(inputs)))
    # CONTRIBUTING.md's lazy-branch contract requires preserving exceptions:
    # a general eager predicate reduction would visit the throwing second item.
    @test_throws JAXEmissionError jax_source(unsupported; want=:value)
    @test !unsupported([0.0, 1.0])
    dynamic = jax_source(guarded; have=(:a, :x), want=:total)
    datasets = (Float64[], [0.7], [0.7, 1.3], [0.0, 1.3],
                [0.7 + i / 100 for i in 1:257])
    prepared = [jax_source(guarded; want=:total, data=(; x)) for x in datasets]
    @test all(s -> s.text == first(prepared).text, prepared)
    ragged = jax_source(guarded_rows; have=(:a, :rows), want=:total)
    if rk_jax_available()
        for x in inputs
            got = rk_jax_evaluate(sources[typeof(x)], :kernel, (x,))
            expected = (all(iszero, x), all(!iszero, x), any(iszero, x), any(!iszero, x))
            @test Tuple(got.value) == expected
        end
        for x in datasets, a in (-0.7, 0.2)
            expected = all(!iszero, x) ? a * sum(x) : a * a
            derivative = all(!iszero, x) ? sum(x) : 2a
            for (src, mode) in ((dynamic, false), (first(prepared), :arguments))
                got = rk_jax_evaluate(src, :kernel, (a, x); grad=true, prepare=mode)
                @test got.value ≈ expected
                @test got.grad ≈ derivative
            end
        end
        for rows in (Vector{Float64}[], [Float64[], [0.7, 1.3], [0.0]],
                     [Float64[], Float64[]], [[0.7], [0.7, 1.3, 2.1]])
            got = rk_jax_evaluate(ragged, :kernel, (0.2, rows); grad=true)
            @test got.value ≈ sum((all(!iszero, row) ? 0.2sum(row) : 0.2^2
                                  for row in rows); init=0.0)
            @test got.grad ≈ sum((all(!iszero, row) ? sum(row) : 0.4
                                 for row in rows); init=0.0)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "JAX array expressions of dotted zero, one, inv and their kind" begin
    V = Vector{Float64}
    sum_types = (x = V, shift = V, adds = Vector{Bool})
    text(src) = string(src)
    helpers(src) = count(startswith("def "), split(text(src), '\n'))
    src = jax_source(cleared_sum; have = keys(sum_types), want = :added, types = sum_types)
    @test occursin("added = jnp.where(adds, x - shift, jnp.zeros_like(shift))", text(src))
    @test helpers(src) == 1
    src = jax_source(cleared_sum; have = (:shift,), want = :cleared, types = (shift = V,))
    @test occursin("cleared = jnp.zeros_like(shift)", text(src))
    @test helpers(src) == 1

    wants = (:zeros_, :ones_, :units, :inverse, :floats, :are_zero, :are_one, :radians, :degrees)
    functions = (zero, one, oneunit, inv, float, iszero, isone, deg2rad, rad2deg)
    # A square matrix: `one.(A)` is ones, where `one(A)` is the identity.
    inputs = ([0.0, -0.0, 1.0, -2.5, Inf, NaN], Float64[], [1.0 2.0; 0.5 -4.0], [0, 1, -3])
    sources = [jax_source(array_expressions; have = (:x,), want = wants, types = (x = typeof(x),))
               for x in inputs]
    for src in sources
        @test !occursin("vectorize", text(src))
        @test helpers(src) == 1
    end
    fills = jax_source(complex_fills; have = (:x,), want = :total)
    @test !occursin("vectorize", text(fills))

    rows = [[0.7, 1.0, -2.0], Float64[], [1.3]]
    cells = [jax_source(expression_cells; have = (:a, :rows), want = :total, data = (:rows,),
                        plate_layout) for plate_layout in (:padded, :chains)]
    @test all(src -> !occursin("vectorize", text(src)), cells)
    @test !occursin("scalar_fn=True)", text(cells[2]))
    prepared = jax_source(prepared_expressions; have = (:a, :x, :k), want = :total, data = (:x, :k))
    @test !occursin("vectorize", text(prepared))

    if rk_jax_available()
        for (x, src) in zip(inputs, sources)
            got = Tuple(rk_jax_evaluate(src, :kernel, (x,)).value)
            for (value, f) in zip(got, functions)
                expected = x isa Matrix ? collect(eachrow(f.(x))) : f.(x)
                @test isapprox(value, expected; rtol = 1e-14, nans = true)
                # The driver returns a `Bool` array as numbers.
                isempty(x) || x isa Matrix || eltype(expected) === Bool ||
                    @test eltype(value) == eltype(expected)
            end
        end
        x = [0.5, -2.0]
        got = rk_jax_evaluate(fills, :kernel, (x,))
        @test got.value ≈ sum(real, one.(complex.(x, x)) .+ inv.(complex.(x, x)))
        native = prepare(expression_cells; have = (:a, :rows), want = :total)
        for src in cells
            got = rk_jax_evaluate(src, :kernel, (0.8, rows); grad = true, prepare = true)
            @test got.value ≈ native(0.8, rows)
            # `s * inv(s * r)` does not depend on `s`.
            @test got.grad ≈ sum(sum(2 .+ isone.(r); init = 0.0) for r in rows)
        end
        x, k = [0.5, -2.0, 1.5], [0, 2, 1]
        got = rk_jax_evaluate(prepared, :kernel, (0.8, x, k); grad = true, prepare = true)
        native = prepare(prepared_expressions; have = (:a, :x, :k), want = :total)
        @test got.value ≈ native(0.8, x, k)
        @test got.grad ≈ native(1.0, x, k)
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
