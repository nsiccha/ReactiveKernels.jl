module PlateFoldReductionTests
using ReactiveKernels, Enzyme, Test
import ReactiveKernelsJS
using LinearAlgebra: dot
using Statistics: mean
using LogExpFunctions: logsumexp
const RK = ReactiveKernels
include("../../ReactiveKernelsJAX/test/jax_python.jl")
include("prepared_structure.jl")
const summation = sum
const plus = +

macro scalarfold(signature, reduction)
    esc(quote
        @kernel $signature = begin
            cells = plate(x, Ref(a)) do xi, a
                a * xi
            end
            folded = $reduction
            return folded
        end
    end)
end

@scalarfold identity_sum(x::Vector{Float64}, a::Float64) Base.sum(Base.identity, cells)
@scalarfold plus_reduce(x::Vector{Float64}, a::Float64) reduce(plus, cells)
@scalarfold mapped_plus(x::Vector{Float64}, a::Float64) mapreduce(identity, +, cells)
@scalarfold seeded(x::Vector{Float64}, a::Float64) summation(cells; init = 0.0)
@scalarfold average(x::Vector{Float64}, a::Float64) mean(cells)
@scalarfold weighted(x::Vector{Float64}, w::Vector{Float64}, a::Float64) dot(w, cells)
@scalarfold offset_sum(x::Vector{Float64}, a::Float64) sum(cells; init = 4.0)
@scalarfold non_identity(x::Vector{Float64}, a::Float64) sum(abs, cells)
@scalarfold matrix_dot(x::Matrix{Float64}, w::Vector{Float64}, a::Float64) dot(cells, w)
@scalarfold self_dot(x::Vector{Float64}, a::Float64) dot(cells, cells)
@scalarfold narrow_add(x::Vector{Int8}, a::Int8) reduce(+, cells)
@scalarfold bool_sum(x::Vector{Bool}, a::Bool) sum(identity, cells)
@scalarfold unsigned_sum(x::Vector{UInt8}, a::UInt8) sum(identity, cells)
@scalarfold narrow_sum(x::Vector{Int8}, a::Int8) sum(identity, cells)
@scalarfold nested_expr(x::Vector{Float64}, a::Float64) 2 * reduce(+, cells)
const captured_sum = let identity = x -> x + 7
    @kernel begin
        x::Vector{Float64}
        cells = plate(x) do xi
            2xi
        end
        result = sum(identity, cells)
        return result
    end
end

@kernel mean2(x::Matrix{Float64}, y::Matrix{Float64}) = begin
    terms = plate(x, y) do x, y
        x + y
    end
    return mean(terms)
end

custom_add(x, y) = x + y
@scalarfold leftfold(x::Vector{Float64}, a::Float64) foldl(+, cells; init = 0.0)
@scalarfold customfold(x::Vector{Float64}, a::Float64) reduce(custom_add, cells)
@scalarfold squared_sum(x::Vector{Float64}, a::Float64) sum(abs2, cells)
@scalarfold product(x::Vector{Float64}, a::Float64) prod(cells)
@scalarfold largest(x::Vector{Float64}, a::Float64) maximum(cells)
@scalarfold integer_seed(x::Vector{Float64}, a::Float64) sum(cells; init = 0)
@scalarfold other_weights(x::Vector{Float64}, w, a::Float64) dot(w, cells)
@scalarfold float32_weights(x::Vector{Float64}, w::Vector{Float32}, a::Float64) dot(w, cells)
@scalarfold plain_sum(x::Vector{Float64}, a::Float64) sum(cells)

@kernel two_sums(x::Vector{Float64}) = begin
    terms = plate(x) do xi
        exp(-xi)
    end
    a = sum(terms)
    b = sum(terms)
    return a + 2b
end
@kernel two_kinds(x::Vector{Float64}) = begin
    terms = plate(x) do xi
        exp(-xi)
    end
    a = sum(terms)
    b = logsumexp(terms)
    return a + 2b
end
@kernel two_kinds_any(x) = begin
    terms = plate(x) do xi
        exp(-xi)
    end
    a = sum(terms)
    b = logsumexp(terms)
    return a + 2b
end

# The loop also gives the derivative with respect to a, including for infinite
# cells. Empty mean returns NaN and has no cells contributing a derivative.
function reference(x, w, a; counted = false)
    value, derivative = 0.0, 0.0
    for i in eachindex(x, w)
        value += w[i] * (a * x[i])
        derivative += w[i] * x[i]
    end
    counted || return value, derivative
    value / length(x), isempty(x) ? 0.0 : derivative / length(x)
end
agree(x, y) = isapprox(x, y; nans = true)
streamed(k) = occursin("_plate_total_add", string(code_expr(k)))

const same_map = identity
@scalarfold mean_id(x::Vector{Float64}, a::Float64) mean(same_map, cells)
@scalarfold nested_mean_id(x::Vector{Float64}, a::Float64) 2mean(Base.identity, cells)
@scalarfold mean_abs(x::Vector{Float64}, a::Float64) mean(abs, cells)
@scalarfold sum_all(x::Vector{Float64}, a::Float64) sum(cells; dims = :)
@scalarfold sum_all_init(x::Vector{Float64}, a::Float64) sum(identity, cells; dims = :, init = 0.0)
@scalarfold sum_offset_all(x::Vector{Float64}, a::Float64) sum(cells; init = 3.0, dims = :)
@scalarfold reduce_all(x::Vector{Float64}, a::Float64) reduce(+, cells; dims = :)
@scalarfold mapped_all(x::Vector{Float64}, a::Float64) mapreduce(identity, +, cells; dims = :)
@scalarfold mean_all(x::Vector{Float64}, a::Float64) mean(cells; dims = :)
@scalarfold mean_id_all(x::Vector{Float64}, a::Float64) mean(identity, cells; dims = :)
@scalarfold mean_cols(x::Matrix{Float64}, a::Float64) mean(cells; dims = 1)
@scalarfold matrix_mean_id(x::Matrix{Float64}, a::Float64) mean(identity, cells; dims = :)
@scalarfold sum_maybe_scalar(x, a::Float64) sum(cells; dims = :)
const captured_mean = let same_map = abs
    @kernel begin
        x::Vector{Float64}
        cells = plate(x) do xi
            2xi
        end
        result = mean(same_map, cells)
        return result
    end
end

const map_calls = Ref(0)
function counted_map(x)
    map_calls[] += 1
    x + map_calls[]
end
const two_captured_means = let same_map = counted_map
    @kernel begin
        x::Vector{Float64}
        cells = plate(x) do xi
            2xi
        end
        result = mean(same_map, cells) + mean(same_map, cells)
        return result
    end
end

@testset "whole-array reductions and a mean with an identity mapper" begin
    a = 0.75
    for spec in (sum_all, sum_all_init, reduce_all, mapped_all, mean_all,
                 mean_id, mean_id_all)
        counted = spec in (mean_all, mean_id, mean_id_all)
        k = prepare(spec; type_stability = :error)
        @test streamed(k)
        for x in (Float64[], [3.0], [1.0, -3.0, 4.0])
            want, slope = reference(x, ones(length(x)), a; counted)
            @test agree(k(x, a), want)
            @test last(Enzyme.gradient(Enzyme.Reverse, k, Enzyme.Const(x), a)) ≈ slope
        end
        sizes = []
        for n in (16, 160)
            x = repeat([-3.0, 2.0], n)
            bound = prepare(spec; bound = (; x), exemplars = (a,))
            want, slope = reference(x, ones(length(x)), a; counted)
            @test bound(a) ≈ want
            @test only(Enzyme.gradient(Enzyme.Reverse, bound, a)) ≈ slope
            push!(sizes, prepared_structure(code_expr(bound)))
        end
        @test sizes[1] == sizes[2]
    end
    m = [1.0 2.0; -3.0 7.0]
    @test streamed(prepare(matrix_mean_id))
    @test prepare(matrix_mean_id)(m, a) ≈ mean(a .* m)
    @test prepare(mean_cols)(m, a) == mean(a .* m; dims = 1)
    @test prepare(mean_abs)(vec(m), a) == mean(abs, a .* vec(m))
    @test prepare(nested_mean_id)(vec(m), a) ≈ 2mean(a .* vec(m))
    both = prepare(two_captured_means)
    map_calls[] = 0
    expected = mean(counted_map, 2 .* vec(m)) + mean(counted_map, 2 .* vec(m))
    expected_calls = map_calls[]
    map_calls[] = 0
    @test both(vec(m)) == expected
    @test map_calls[] == expected_calls
    @test prepare(captured_mean)(vec(m)) == mean(abs, 2 .* vec(m))
    @test prepare(sum_offset_all)(vec(m), a) == sum(a .* m) + 3.0
    k = prepare(sum_maybe_scalar)
    @test !streamed(k)
    @test k(vec(m), a) == sum(a .* m)
    # A broadcast without axes produces a scalar, on which Julia rejects dims.
    @test_throws MethodError k(2.0, a)
end

@testset "resolved folds of a plate" begin
    for spec in (identity_sum, plus_reduce, mapped_plus, seeded, average, weighted, nested_expr)
        k = prepare(spec; type_stability = :error)
        @test streamed(k)
        for x in (Float64[], [2.0], [-1.0, 2.0, 5.0], [Inf], [-Inf, Inf], [NaN])
            w = spec === weighted ? Float64.(eachindex(x)) : ones(length(x))
            spec === nested_expr && fill!(w, 2.0)
            a = 0.75
            args = spec === weighted ? (x, w) : (x,)
            expected, derivative = reference(x, w, a; counted = spec === average)
            @test agree(k(args..., a), expected)
            grad = Enzyme.gradient(Enzyme.Reverse, k, map(Enzyme.Const, args)..., a)
            @test agree(last(grad), derivative)
        end
    end
    @test_throws DimensionMismatch prepare(weighted)([1.0, 2.0], [1.0], 3.0)
    m = [1.0 3.0; 2.0 4.0]
    w = [7.0, 2.0, 1.0, -3.0]
    @test prepare(matrix_dot; type_stability = :error)(m, w, 2.0) == dot(2 .* vec(m), w)
    both = prepare(weighted; want = (:cells, :folded))
    @test both([2.0, -1.0], [3.0, 5.0], 2.0) == ([4.0, -2.0], 2.0)
    @test prepare(captured_sum)([1.0, 2.0]) == 20.0
    @test prepare(offset_sum)([1.0, 2.0], 2.0) == 10.0
    @test prepare(non_identity)([-2.0, 1.0], 2.0) == 6.0
    @test prepare(self_dot)([2.0, -3.0], 0.5) == 3.25
    @test prepare(narrow_add)(Int8[100,100], Int8(1)) === Int8(-56)
    @test prepare(narrow_sum)(Int8[100,100], Int8(1)) === 200
    for (spec, x, a) in ((bool_sum, fill(true, 9), true),
            (unsigned_sum, fill(UInt8(200), 9), UInt8(1)), (narrow_sum, fill(Int8(100), 9), Int8(1)))
        folded = prepare(spec; bound = (; x), exemplars = (a,))
        @test folded(a) == sum(x .* a)
        # An `Int` counts the rows, where Julia's sum of `UInt8` is a `UInt`.
        spec === unsigned_sum || @test typeof(folded(a)) === typeof(sum(x .* a))
    end
    x, y = reshape([1.0, 2.0], :, 1), reshape([10.0, 20.0, 40.0], 1, :)
    @test prepare(mean2; type_stability = :error)(x, y) ≈ mean(x .+ y)
end

@testset "materialized folds and the weight boundary" begin
    x, a = [-1.0, 2.0, 3.0], 0.5
    cells = a .* x
    for (spec, f) in ((leftfold, v -> foldl(+, v; init = 0.0)),
            (customfold, v -> reduce(custom_add, v)), (squared_sum, v -> sum(abs2, v)),
            (product, prod), (largest, maximum))
        k = prepare(spec)
        @test !streamed(k)
        @test k(x,a) == f(cells)
    end
    for data in (Float64[], [0.5], [Inf])
        @test isequal(prepare(plain_sum)(data, a), sum(a .* data))
        @test prepare(integer_seed)(data, a) === sum(a .* data; init = 0)
        @test isequal(prepare(average)(data, a), mean(a .* data))
    end
    for w in (Bool[true,false,true], Int[2,3,-1], ComplexF64[1+im,2-im,-1],
              view([2., 4., 1., 3., -1.], 1:2:5))
        k = prepare(other_weights; exemplars = (x, w, a))
        @test k(x, w, a) == dot(w, cells)
        @test !streamed(k)
    end
    wf = Float32[2,3,-1]
    k = prepare(float32_weights)
    @test streamed(k)
    @test k(x,wf,a) == dot(wf,cells)
    @test last(Enzyme.gradient(Enzyme.Reverse,k,Enzyme.Const(x),Enzyme.Const(wf),a)) == dot(wf,x)
    @test prepare(weighted)(x, x, a) == dot(x, cells)
    @test only(Enzyme.gradient(Enzyme.Reverse, prepare(weighted; bound = (; x, w=x)), a)) ≈ dot(x,x)
    function err(f)
        try
            f()
        catch e
            return sprint(showerror, e)
        end
        nothing
    end
    bad = [1.0]
    @test err(() -> prepare(weighted)(x, bad, a)) == err(() -> dot(bad,cells))
    m = reshape(x, :, 1)
    @test err(() -> prepare(matrix_dot)(m, bad, a)) == err(() -> dot(a .* m,bad))
end

@testset "two selected folds of one plate" begin
    x = collect(range(-1.0, 1.0; length=256))
    cells = exp.(-x)
    allocated(k, x) = @allocated k(x)
    for spec in (two_sums, two_kinds)
        k = prepare(spec)
        other = spec === two_sums ? sum(cells) : logsumexp(cells)
        weights = spec === two_sums ? ones(length(x)) : exp.(cells .- other)
        @test k(x) ≈ sum(cells) + 2other
        @test only(Enzyme.gradient(Enzyme.Reverse, k, x)) ≈ -cells .* (1 .+ 2 .* weights)
        @test allocated(k, x) == 0
    end
end

# A plate over a scalar is Julia's zero-axis broadcast: one cell, which each
# selected reduction reads by itself.
@testset "two selected folds of a plate without an axis" begin
    k = prepare(two_kinds_any)
    for x in (0.5, fill(0.5), [0.5], [0.5, -1.0, 2.0], Float64[])
        cells = (xi -> exp(-xi)).(x)
        @test k(x) ≈ sum(cells) + 2logsumexp(cells)
    end
    @test only(Enzyme.gradient(Enzyme.Reverse, k, 0.5)) ≈ -3exp(-0.5)
end

@testset "JAX reduces the resolved additive operator" begin
    m = [1.0 3.0; 2.0 4.0]
    w = [7.0, 2.0, 1.0, -3.0]
    matrix_source = jax_source(matrix_dot; want = :folded)
    if rk_jax_available()
        actual = rk_jax_evaluate(matrix_source, :kernel, (m, w, 2.0); grad = true)
        @test actual.value == 2 * dot(vec(m), w)
        @test actual.grad == [[14.0, 2.0], [4.0, -6.0]]
    end
    for spec in (plain_sum, identity_sum, seeded, plus_reduce, mapped_plus, average, weighted)
        # Each spec has one output, `folded`; naming it makes `kernel` return
        # that value, not the one-element tuple of the declared outputs.
        source = jax_source(spec; want = :folded)
        if spec === mapped_plus || spec === plus_reduce
            @test occursin("jnp.sum(", source.text)
        end
        if rk_jax_available()
            x, a = [1.0, -3.0], 2.0
            w = spec === weighted ? [3.0, 2.0] : ones(length(x))
            args = spec === weighted ? (x, w, a) : (x, a)
            result = rk_jax_evaluate(source, :kernel, args; grad = true)
            factor = spec === average ? a / length(x) : a
            @test result.value == factor * dot(x, w)
            @test result.grad == factor .* w
        end
    end
end

@testset "JavaScript executes the resolved folds" begin
    node = Sys.which("node")
    mktempdir() do dir
        for (i, spec) in enumerate((plain_sum, identity_sum, seeded, plus_reduce, average, weighted))
            src = RK.js_source(spec)
            @test occursin("export function kernel", src)
            node === nothing && continue
            path = joinpath(dir, "fold.mjs")
            args = spec === weighted ? "[1,-3], [3,2], 2" : "[1,-3], 2"
            reference = spec === weighted ? -6.0 : spec === average ? -2.0 : -4.0
            write(path, src, "\nconsole.log(kernel(", args, "));\n")
            @test parse(Float64, strip(read(`$node $path`, String))) == reference
        end
    end
end

@testset "fold lowering retains iteration as the observation count grows" begin
    for spec in (identity_sum, seeded, plus_reduce, average, weighted)
        function structure(n)
            x = repeat([1.0, 2.0], n)
            data = spec === weighted ? (; x, w = reverse(x)) : (; x)
            k = prepare(spec; bound = data, exemplars = (0.5,))
            prepared_structure(code_expr(k))
        end
        @test structure(16) == structure(160)
    end
end

@testset "binding and retaining the original fold domain" begin
    for n in (16, 160)
        x = repeat([1.5, 2.0], n)
        for spec in (identity_sum, seeded, plus_reduce, average)
            k = prepare(spec; bound = (; x), exemplars = (1.2,))
            want, grad = reference(x, ones(length(x)), 0.8; counted = spec === average)
            @test k(0.8) ≈ want
            @test only(Enzyme.gradient(Enzyme.Reverse, k, 0.8)) ≈ grad
            both = prepare(spec; want = (:cells, :folded), bound = (; x))
            cells, value = both(0.8)
            @test cells == 0.8 .* x
            @test value ≈ want
        end
    end
end

@kernel log_scores(x::Vector{Float64}, slopes::Vector{Float64}, a::Float64) = begin
    scores = plate(x, slopes, Ref(a)) do b, s, a
        cell::Float64 = b + s*a
        cell
    end
    return logsumexp(scores)
end

@kernel nested_scores(x::Vector{Vector{Float64}}, a::Float64) = begin
    groups = plate(x, Ref(a)) do row, a
        scores = plate(row, Ref(a)) do b, a
            cell::Float64 = b*a
            cell
        end
        reduce(+, scores)
    end
    return sum(groups)
end

@testset "log mass, repeated rows and retained scores" begin
    k = prepare(log_scores; type_stability = :error)
    # offsets, cell slopes, expected log mass, expected derivative at a=0.
    cases = ((Float64[], Float64[], -Inf, 0.0), ([3.0], [-2.0], 3.0, -2.0),
        (fill(1e20, 3), [1.0, -1.0, -1.0], 1e20, -1/3),
        ([0.0, -40.0], [1.0, -1.0], log1p(exp(-40.0)), 1.0),
        ([Inf, Inf], [2.0, -1.0], Inf, 2.0), ([-Inf, -Inf], [2.0, -1.0], -Inf, 0.0),
        ([NaN, 1.0], [2.0, -1.0], NaN, 0.0))
    for (offsets, slopes, v, g) in cases
        @test agree(k(offsets, slopes, 0.0), v)
        @test agree(last(Enzyme.gradient(Enzyme.Reverse, k, Enzyme.Const(offsets),
            Enzyme.Const(slopes), 0.0)), g)
    end
    if rk_jax_available()
        source = jax_source(log_scores; want = only(outputs(log_scores)).name)
        for (offsets, expected) in ((fill(1e20, 3), fill(1/3, 3)),
                                    ([Inf, Inf], [1.0, 0.0]), ([NaN, 1.0], zeros(2)))
            args = (offsets, zeros(length(offsets)), 0.0)
            got = rk_jax_evaluate(source, :kernel, args; grad = true)
            @test got.grad ≈ expected
        end
    end
    emitted = []
    for n in (2, 20, 200)
        x = fill(1e20, 3n)
        slopes = repeat([1.0, -1.0, -1.0], n)
        grouped = prepare(log_scores; bound = (; x, slopes), exemplars = (0.0,))
        push!(emitted, prepared_structure(code_expr(grouped)))
        @test grouped(0.0) == 1e20
        @test only(Enzyme.gradient(Enzyme.Reverse, grouped, 0.0)) ≈ -1/3
        @test any(r -> r.op === RK._plate_repeated_logsumexp, grouped.plan.recipes) ||
              any(op -> op === RK._plate_repeated_logsumexp, RK._kernel_ops(grouped))
        retained = prepare(log_scores; want = (:scores,), bound = (; x, slopes))
        @test retained(0.0) == x
    end
    @test all(==(first(emitted)), emitted)
end

@testset "fold domains with multiple axes and nested rows" begin
    emitted = []
    for n in (16, 160)
        x = reshape(repeat([1.0, 2.0], n), n, 2)
        y = reverse(x)
        k = prepare(mean2; bound = (; x), exemplars = (y,))
        @test k(y) ≈ mean(x .+ y)
        rows = [vec(x[:,1]), Float64[], vec(x[:,2])]
        k = prepare(nested_scores; bound = (; x = rows), exemplars = (0.5,))
        push!(emitted, prepared_structure(code_expr(k)))
        @test k(0.5) == sum(sum, rows) / 2
        @test only(Enzyme.gradient(Enzyme.Reverse, k, 0.5)) ≈ sum(sum, rows)
    end
    @test all(==(first(emitted)), emitted)
end
end
