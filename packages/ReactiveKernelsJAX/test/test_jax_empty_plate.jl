module JAXEmptyPlateTests
using ReactiveKernels, Test
include("jax_python.jl")

@kernel ragged_gather(x::Vector{Float64}, rows::Vector{Vector{Int}}) = begin
    values = plate(rows, Ref(x)) do row, shared
        sum(shared[row])
    end
    total = sum(values)
end

@kernel ragged_scales(a::Float64, rows::Vector{Vector{Float64}}, offsets::Vector{Float64}) = begin
    scales = plate(eachindex(rows), Ref(rows), offsets) do i, rs, offset
        a ./ sqrt.(rs[i] .- offset)
    end
    totals = plate(scales) do row
        terms = plate(row) do scale
            a / scale + log(scale)
        end
        sum(terms)
    end
    total = sum(totals)
end

@traceable function checked_log(x)
    x > 0 || throw(ArgumentError("expected a positive entry"))
    log(x)
end

@kernel ragged_log(a::Float64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows) do row
        sum(checked_log.(a .* row))
    end
    total = sum(totals)
end

# The loop reads two arrays at its index, so it compares their last indices.
@kernel group_effects(q::Vector{Float64}, y::Vector{Float64}, group::Vector{Int}) = begin
    @plate for i in eachindex(y)
        terms[i] = y[i] * q[group[i]]
    end
    total::Float64 = sum(terms)
end
# A range without entries has a first and a last index in Julia.
@traceable range_ends(v) = (first(eachindex(v)), last(eachindex(v)), last(axes(v, 1)),
                            first(2:length(v)), last(2:length(v)))
@kernel ends_of_ranges(a::Float64, v::Vector{Float64}) = begin
    ends = range_ends(v)
    total::Float64 = a * (ends[1] + 10 * ends[2] + 100 * ends[3] + 1000 * ends[4] + 10000 * ends[5])
end
@kernel ends_of_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    ends = plate(rows) do row
        a * (first(eachindex(row)) + 10 * last(eachindex(row)))
    end
    total = sum(ends)
end

@testset "the first and last index of a range without entries" begin
    looked_up = [(group_effects, (:y, :group), args) for args in
                 (([0.5], Float64[], Int[]), (Float64[], Float64[], Int[]), ([0.5, 2.0], [3.0, 4.0], [2, 1]))]
    ends = [(ends_of_ranges, (:v,), (1.5, v)) for v in (Float64[], [7.0], [7.0, 8.0, 9.0])]
    rows = [(ends_of_rows, (:rows,), (1.5, rows)) for rows in ([[1.0, 2.0], Float64[]], [Float64[]])]
    calls = [(; kernel, args, data) for (kernel, names, args) in [looked_up; ends; rows]
             for data in (kernel === ends_of_rows ? (names,) : ((), names))]
    sources = [jax_source(c.kernel; want = :total, c.data) for c in calls]
    # Arrays of different length, and a wrong index, are errors in Julia and in the module.
    failing = [(([0.5], [1.0], Int[]), "mismatch"), (([0.5], Float64[], [1]), "mismatch"),
               (([0.5], [1.0], [2]), "BoundsError")]
    wrong = [(; args, data, message) for (args, message) in failing for data in ((), (:y, :group))]
    for w in wrong
        @test_throws Union{DimensionMismatch,BoundsError} prepare(group_effects; want = :total)(w.args...)
    end
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        got = rk_jax_evaluate_cases([(; src, c.args, grad = true, prepare = !isempty(c.data))
                                     for (src, c) in zip(sources, calls)])
        @testset "$(length(c.data)) prepared, $(c.args)" for (c, r) in zip(calls, got)
            value = prepare(c.kernel; want = :total)(c.args...)
            slope = c.kernel === group_effects ?
                [sum(c.args[2][c.args[3] .== g]; init = 0.0) for g in eachindex(c.args[1])] : value / c.args[1]
            @test get(r, :error, "") == ""
            @test haskey(r, :value) && r.value ≈ value
            @test haskey(r, :grad) && r.grad ≈ slope
        end
        errors = rk_jax_evaluate_cases([(; src = jax_source(group_effects; want = :total, w.data), w.args,
                                         grad = false, prepare = !isempty(w.data)) for w in wrong])
        for (w, r) in zip(wrong, errors)
            @test occursin(w.message, get(r, :error, ""))
        end
    end
end

@testset "empty JAX rows contribute zero through broadcasts and mapped cells" begin
    # Borrowing 4 from the first row would still divide by zero in the
    # second group, whose offset is 4. Both groups read the shared a.
    cases = (([[4.0, 9.0], Float64[], [2.0]], [0.0, 4.0, 1.0]),
             ([Float64[], Float64[]], [0.0, 4.0]),
             ([collect(1.0:32.0), [2.0]], [0.0, 1.0]))
    native = prepare(ragged_scales; want = :total)
    source(rows, offsets) = jax_source(ragged_scales; want = :total, data = (; rows, offsets))
    prepared = source(first(cases)...)
    raw = jax_source(ragged_scales; want = :total)
    grouped = jax_source(ragged_scales; want = :total, data = (:rows, :offsets), plate_layout = :groups)
    packed = jax_source(ragged_scales; want = :total, data = (:rows, :offsets), plate_layout = :chains)
    a = 1.7
    for (rows, offsets) in cases
        @test source(rows, offsets).text == prepared.text
        value = native(a, rows, offsets)
        # On a real entry a/scale is independent of a, and d(log(scale))/da = 1/a.
        grad = sum(length, rows) / a
        if rk_jax_available()
            for (src, mode) in ((raw, false), (prepared, :arguments),
                                (grouped, :arguments), (packed, :arguments))
                groups = src === grouped ? "2" : get(ENV, "RK_JAX_PLATE_GROUPS", nothing)
                got = withenv("RK_JAX_PLATE_GROUPS" => groups) do
                    rk_jax_evaluate(src, :kernel, (a, rows, offsets); grad = :joint, prepare = mode)
                end
                @test got.joint_value ≈ value
                @test got.grad ≈ grad
            end
        end
    end
    if rk_jax_available()
        # The same zero denominator is observable when it belongs to a real row.
        @test isinf(rk_jax_evaluate(prepared, :kernel, (a, [[4.0]], [4.0]); prepare = :arguments).value)
        rows = [[1.0, 2.0], Float64[]]
        checked = jax_source(ragged_log; want = :total, data = (; rows))
        got = rk_jax_evaluate(checked, :kernel, (a, rows); grad = true, prepare = :arguments)
        @test got.value ≈ log(a) + log(2a)
        @test got.grad ≈ 2/a
        @test_throws ErrorException rk_jax_evaluate(checked, :kernel, (a, [[0.0]]); prepare = :arguments)
        mktempdir() do dir
            path = joinpath(dir, "model.py")
            write(path, prepared)
            driver = joinpath(@__DIR__, "jax_empty_rows.py")
            run(`$RK_JAX_PYTHON $driver $path`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "empty JAX plates and ragged gathers perform no indexed reads" begin
    datasets = (([0.3, -0.7], [[1, 2], Int[]]),
                (Float64[], [Int[], Int[]]),
                (Float64[], Vector{Int}[]))
    srcs = [jax_source(ragged_gather; want = :total, data = (; rows)) for (_, rows) in datasets]
    chain = jax_source(ragged_gather; want = :total, data = (:rows,), plate_layout = :chains)
    @test all(s -> s.text == first(srcs).text, srcs)
    native = prepare(ragged_gather; want = :total)
    if rk_jax_available()
        for src in (first(srcs), chain), (x, rows) in datasets
            result = rk_jax_evaluate(src, :kernel, (x, rows);
                                     grad = true, prepare = :arguments)
            @test result.value ≈ native(x, rows)
            @test result.grad ≈ Float64[sum(count(==(i), row) for row in rows; init = 0)
                                 for i in eachindex(x)]
        end
        # CONTRIBUTING.md's lazy-branch contract: skipping an empty domain
        # must not suppress a real indexed read in a nonempty domain.
        @test_throws BoundsError native(Float64[], [[1]])
        @test_throws ErrorException rk_jax_evaluate(first(srcs), :kernel,
            (Float64[], [[1]]); prepare = :arguments)
        for (values, indices) in ((Float64[], [[1]]), ([1.0, 2.0], [[2], [3,1]]),
                                  ([1.0], [Int[], [0]]))
            @test_throws BoundsError native(values, indices)
            @test_throws "BoundsError" rk_jax_evaluate(chain, :kernel, (values, indices); prepare = :arguments)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
