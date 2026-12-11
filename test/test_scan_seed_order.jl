using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# Seed dependencies follow statement order, including across carried arrays.
@kernel _interleaved_scan_seeds(x::Vector{Float64}, scale::Float64) = begin
    @scan begin
        a[1] = scale * x[1]
        b[1] = 2a[1]
        a[2] = b[1] + x[2]
        b[2] = a[2] + a[1]
        for t in 3:length(x)
            a[t] = scale * a[t - 1] + b[t - 2] + x[t]
            b[t] = b[t - 1] + a[t]
        end
    end
    total::Float64 = sum(a) + sum(b)
    return (a, b)
end

function _interleaved_seed_reference(x, scale)
    a, b = zeros(length(x)), zeros(length(x))
    a[1] = scale * x[1]
    b[1] = 2a[1]
    a[2] = b[1] + x[2]
    b[2] = a[2] + a[1]
    for t in 3:length(x)
        a[t] = scale * a[t - 1] + b[t - 2] + x[t]
        b[t] = b[t - 1] + a[t]
    end
    (a, b)
end

@kernel _history_scan_seeds(x::Vector{Float64}, scale::Float64) = begin
    @scan begin
        a[1] = scale * x[1]
        a[2] = a[1] + x[2]
        b[1] = a[2] # a higher index is available when its fill came first
        b[2] = b[1] + a[1]
        for t in 3:length(x)
            a[t] = scale * sum(b[s] for s in 1:(t - 1); init = 0.0) + x[t]
            b[t] = b[t - 1] + a[t]
        end
    end
    total::Float64 = sum(a) + sum(b)
    return (a, b)
end

function _history_seed_reference(x, scale)
    a, b = zeros(length(x)), zeros(length(x))
    a[1] = scale * x[1]
    a[2] = a[1] + x[2]
    b[1] = a[2]
    b[2] = b[1] + a[1]
    for t in 3:length(x)
        a[t] = scale * sum(b[1:(t - 1)]) + x[t]
        b[t] = b[t - 1] + a[t]
    end
    (a, b)
end

_seed_order_loops(ex) = ex isa Expr ? Int(ex.head === :for) +
    sum(_seed_order_loops, ex.args; init = 0) : 0

@testset "scan seeds follow authored dependencies" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (spec, oracle) in ((_interleaved_scan_seeds, _interleaved_seed_reference),
                           (_history_scan_seeds, _history_seed_reference))
        kernel = prepare(spec; type_stability = :error)
        @test count(r -> r.kind === :scan, recipe_inventory(spec)) == 1
        loop_counts = Int[]
        for n in (2, 3, 11)
            x = [cos(i) for i in 1:n]
            before = copy(x)
            for scale in (0.2, 0.6)
                actual = kernel(x, scale)
                expected = oracle(x, scale)
                @test actual[1] ≈ expected[1]
                @test actual[2] ≈ expected[2]
                @test x == before
                @test !Base.mightalias(actual[1], x)
                @test !Base.mightalias(actual[1], actual[2])
            end
            total = prepare(spec; want = :total, bound = (; x))
            push!(loop_counts, _seed_order_loops(code_expr(total)))
            ad = prepare_ad(total, backend, 0.4; active = :scale)
            value, gradient = ad_value_and_gradient(ad, 0.4)
            f(s) = sum(sum, oracle(x, s))
            @test value ≈ f(0.4)
            @test gradient ≈ (f(0.400001) - f(0.399999)) / 2e-6 rtol = 1e-6 atol = 1e-8
        end
        # Binding different lengths retains the same recurrence loops.
        @test first(loop_counts) > 0
        @test allequal(loop_counts)
    end
end

# The reported shape has a vector seed and a scalar seed that reduces it,
# with one scan per ragged plate cell. The inactive arm must not read x[1].
@kernel _plate_scan_seeds(groups::Vector{Vector{Float64}}, scale::Float64) = begin
    @plate for i in eachindex(groups)
        x = groups[i]
        initial = isempty(x) ? 0.0 : x[1]
        @scan begin
            a[1] = scale .* [initial, 2initial]
            b[1] = sum(a[1])
            for t in 2:length(x)
                a[t] = 0.5 .* a[t - 1] .+ x[t]
                b[t] = sum(a[t])
            end
        end
        result[i] = sum(b)
    end
    total::Float64 = sum(result)
    return result
end

function _plate_seed_reference(groups, scale)
    map(groups) do x
        isempty(x) && return 0.0
        a = scale .* [x[1], 2x[1]]
        total = sum(a)
        for t in 2:length(x)
            a = 0.5 .* a .+ x[t]
            total += sum(a)
        end
        total
    end
end

@testset "dependent vector seeds in ragged plate cells" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    kernel = prepare(_plate_scan_seeds; type_stability = :error)
    for groups in (Vector{Float64}[], [Float64[]], [[0.3]],
                   [Float64[], [0.2], [0.1, 0.4, -0.3, 0.5]])
        before = deepcopy(groups)
        @test kernel(groups, 0.7) ≈ _plate_seed_reference(groups, 0.7)
        @test groups == before
        total = prepare(_plate_scan_seeds; bound = (; groups), want = :total)
        ad = prepare_ad(total, backend, 0.7; active = :scale)
        value, gradient = ad_value_and_gradient(ad, 0.7)
        f(s) = sum(_plate_seed_reference(groups, s))
        @test value ≈ f(0.7)
        @test gradient ≈ (f(0.700001) - f(0.699999)) / 2e-6 atol = 1e-8 rtol = 1e-6
    end
end

@testset "scan seeds reject reads before their fill" begin
    # These reads have no value in sequential Julia: self references, cycles,
    # and a smaller-index seed that is nevertheless written later.
    for seeds in (:(a[1] = a[1]),
                  quote a[1] = b[1]; b[1] = a[1] end,
                  quote a[1] = 1.0; a[2] = b[1]; b[1] = 2.0; b[2] = 3.0 end)
        seed_stmts = seeds.head === :block ? seeds.args : Any[seeds]
        scan = :(@scan begin
            $(seed_stmts...)
            for t in 3:5
                a[t] = a[t - 1]
                b[t] = b[t - 1]
            end
        end)
        @test_throws "before that seed is filled" ReactiveKernels._kernel_scan_loop_statements(
            scan, @__MODULE__, nothing)
    end
end
