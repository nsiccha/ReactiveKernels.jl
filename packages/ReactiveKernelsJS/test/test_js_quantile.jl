module TestJSQuantile

using ReactiveKernels, ReactiveKernelsJS, Statistics, Test

const V = Vector{Float64}

@kernel quantiles(x::V, p::V) = begin
    q = Statistics.quantile(x, p)
end
@kernel quartiles(x::V) = begin
    q = quantile(x, [0.25, 0.5, 0.75])
end
@kernel guarded(x::V, p::Float64, active::Bool) = begin
    q = active ? quantile(x, p) : 0.0
end
@kernel rows(xs::Vector{V}, p::V) = begin
    q = plate(xs, Ref(p)) do x, probs
        quantile(x, probs)
    end
end
@kernel ordered(x::V) = begin
    q = sort(x)
end

# Statistics 1.11 rounds the place between two entries once, with `fma`; the
# module rounds it twice, as Statistics 1.10 does. The last bit may differ there.
const FUSED = quantile(collect(1.0:6.0), 0.4) == 3.0
same(a, b) = isequal(a, b) || FUSED && size(a) == size(b) && all(isapprox.(a, b; rtol = 2eps()))

function check(k, cases)
    source = js_source(k; name = :sample)
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "Node is unavailable"
        return source
    end
    for vectors in (:array, :float64array)
        results = js_run(source, :sample, cases; vectors)
        @test length(results) == length(cases)
        for (args, r) in zip(cases, results)
            @test !r.inputs_mutated
            expected = try
                k(args...)
            catch e
                e isa Union{ArgumentError,InexactError} || rethrow()
                e
            end
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                @test r.value isa typeof(expected)
                @test same(r.value, expected)
            end
        end
    end
    source
end

@testset "Sample quantiles share an ordering" begin
    @test Base.get_extension(ReactiveKernelsJS, :ReactiveKernelsJSStatisticsExt) !== nothing
    x = [11.0, -2.0, 3.0, 3.0, 0.0, 2.0]
    p = [1.0, 0.75, 0.0, 0.25, 0.75]
    source = check(prepare(quantiles; want = :q), [
        (x, p), ([2.5], p), (reverse(x), [0.5]), (p, p),
        ([-floatmax(), floatmax()], p), ([1.0, nextfloat(1.0)], p),
        ([-Inf, 1.0, Inf], p), ([0.0, -0.0, -0.0], p),
        (collect(512.0:-1:1.0), collect(0.0:0.01:1.0)),
        (x, V()), (V(), V()), ([NaN], V()), (V(), p), ([NaN, 1.0], p),
        (x, [-0.01]), (x, [0.5, 1.01]), (x, [1e16]), (x, [-1e100]),
        (x, [NaN]), (x, [Inf]), (V(), [NaN]), ([NaN], [Inf])])
    @test count(".sort(", source) == 1
    check(prepare(quartiles; want = :q), [(x,), (reverse(x),)])
    check(prepare(guarded; want = :q),
          [(x, 0.4, true), (V(), 0.5, false), ([NaN], Inf, false), (x, 2.0, true)])
    check(prepare(rows; want = :q), [([[2.0], x, reverse(x)], p)])
    check(prepare(ordered; want = :q), [(x,), ([NaN, 0.0, -0.0, Inf, -Inf],), (V(),)])
    # Increasing either bound vector changes only the data in the module.
    for (key, values, cases) in ((:p, p, [(x,), ([3.0],)]), (:x, x, [(p,), ([0.3],)]))
        bodies = String[]
        for n in (1, 32)
            bound = prepare(quantiles; want = :q, bound = (; key => repeat(values, n)))
            js = check(bound, cases)
            push!(bodies, replace(js, r"(?m)^const _rk_bound_.*\n+" => ""))
        end
        @test bodies[1] == bodies[2]
        @test count(".sort(", bodies[1]) == 1
    end
end

end
