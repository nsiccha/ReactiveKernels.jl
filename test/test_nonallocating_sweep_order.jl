using ReactiveKernels
using MutatingFunctions
using DifferentiationInterface
import Enzyme
using Test

include(joinpath(@__DIR__, "fixtures", "nonallocating_called_ops.jl"))

@testset "row sweeps preserve the order of repeated reads in reverse" begin
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    function check_reverse(k, r, expected, x, args...)
        @test iszero(k(x, args...))
        g = similar(x)
        value, _ = ad_value_and_gradient!(r, g, x, args...)
        @test iszero(value)
        @test g == expected
        fill!(g, 0)
        Enzyme.autodiff(Enzyme.Reverse, k, Enzyme.Active,
                        Enzyme.Duplicated(x, g), map(Enzyme.Const, args)...)
        @test g == expected
    end

    gather = @kernel gathered_scan(x::Vector{Float64}, ix::Matrix{Int},
                                   w::Matrix{Float64}) = begin
        u = cumsum(x[ix]; dims = 2)
        p = hcat(ones(size(u, 1)), u)
        score = sum(p .* w)
    end
    x = [0.25, -0.25, -0.25, -0.25]
    ix = [2 1; 1 3; 4 1]
    k = prepare_nonallocating(gather; have = (:x, :ix, :w), want = :score)
    @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(k)) == 1
    r = prepare_ad(k, backend, x, copy(ix), zeros(3, 3); active = :x,
                   type_stability = :error, type_stability_level = :all)

    # A singleton read can be shared by every row even without a gather.
    # Check both an expanded scan and a broadcast operand beside a scan.
    expanded = @kernel expanded_scan(x::Matrix{Float64}, w::Matrix{Float64}) = begin
        u = cumsum(x; dims = 2)
        score = sum(u .* w)
    end
    beside = @kernel beside_scan(x::Matrix{Float64}, a::Matrix{Float64},
                                 w::Matrix{Float64}) = begin
        u = cumsum(a; dims = 2)
        score = sum((u .+ x) .* w)
    end
    m = zeros(2, 2)
    ke = prepare_nonallocating(expanded; have = (:x, :w), want = :score)
    kb = prepare_nonallocating(beside; have = (:x, :a, :w), want = :score)
    for kernel in (ke, kb)
        @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(kernel)) == 1
    end
    re = prepare_ad(ke, backend, m, copy(m); active = :x,
                    type_stability = :error, type_stability_level = :all)
    rb = prepare_ad(kb, backend, m, copy(m), copy(m); active = :x,
                    type_stability = :error, type_stability_level = :all)
    for (large, residual) in ((1e16, 1.0), (1e308, 1e308))
        # Column-wise reverse adds large and -large before residual.
        # Row-wise reverse loses the unit or overflows before cancellation.
        w = hcat(zeros(3, 2), [-large, residual, large])
        check_reverse(k, r, [residual, -large, residual, large], x, ix, w)
        weights = [0.0 -large; residual large]
        check_reverse(ke, re, fill(residual, 1, 1), zeros(1, 1), weights)
        check_reverse(kb, rb, fill(residual, 1, 1), zeros(1, 1), m, weights)
    end
    check_reverse(k, r, [5.0, 0.0, 3.0, 2.0], x, [4 1; 1 3],
                  [0.0 0.0 2.0; 0.0 0.0 3.0])
end

@testset "a scan can expand inside another scan's broadcast" begin
    spec = @kernel nested_expansion(x::Matrix{Float64}, w::Matrix{Float64}) = begin
        u = cumsum(x; dims = 2)
        v = cumsum(u .* w; dims = 2)
        score = sum(v)
    end
    k = prepare_nonallocating(spec; have = (:x, :w), want = :score)
    @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(k)) == 1
    w = ones(4, 3)
    r = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), copy(w), w; active = :x,
                   type_stability = :error, type_stability_level = :all)
    function check_shape(r, x, w, expected)
        g = similar(x)
        ad_value_and_gradient!(r, g, x, w)
        @test g == expected
        @test (@allocated ad_value_and_gradient!(r, g, x, w)) == 0
    end
    check_shape(r, ones(1, 3), w, [24.0 12.0 4.0])
    check_shape(r, ones(4, 1), w, fill(6.0, 4, 1))
    check_shape(r, ones(1, 1), w, fill(24.0, 1, 1))
    check_shape(r, copy(w), w, repeat([6.0 3.0 1.0], 4, 1))
end

@testset "two running products followed by gathered row totals" begin
    function shifted(m, shifts)
        pad = m * length(shifts) + 1
        [i <= s ? pad : (j - 1) * m + i - s for i in 1:m, (j, s) in enumerate(shifts)]
    end
    spec = @kernel shifted_scan(x::Vector{Float64}, ix::Matrix{Int},
                                 w::Matrix{Float64}, ids::Matrix{Int}) = begin
        scale = x[1]
        u = cumprod(1 .- x[ix]; dims = 2)
        p = hcat(ones(size(u, 1)), cumprod(1 .- scale .* u; dims = 2))
        t = p .* w
        z = vec(sum(vcat(vec(t), -0.5)[ids]; dims = 2)) .+ 0.125
        score = sum(abs2, z)
    end
    x = [0.2,0.3,0.4,0.5]
    ix = [2 3; 3 2; 4 2]
    w = reshape(sin.(1:9), 3, 3)
    ids = shifted(3, [0,1,2])
    k = prepare_nonallocating(spec; have=(:x,:ix,:w,:ids), want=:score)
    backend = AutoEnzyme(mode=Enzyme.Reverse)
    function prep(kernel)
        prepare_ad(kernel, backend, x, ix, w, ids; active=:x,
                   type_stability=:error, type_stability_level=:all)
    end
    r = prep(k)
    ref = prep(ReactiveKernels._ad_na_ordered(deepcopy(k)))
    function run_one(r, x, ix, w, ids)
        g = similar(x)
        v, _ = ad_value_and_gradient!(r, g, x, ix, w, ids)
        b = @allocated ad_value_and_gradient!(r, g, x, ix, w, ids)
        v, g, b
    end
    function check(x, ix, w, ids)
        u = cumprod(1 .- x[ix]; dims = 2)
        t = hcat(ones(size(u, 1)), cumprod(1 .- x[1] .* u; dims = 2)) .* w
        expected = sum(abs2, vec(sum(vcat(vec(t), -0.5)[ids]; dims = 2)) .+ 0.125)
        v, g, b = run_one(r, x, ix, w, ids)
        v0, g0, _ = run_one(ref, x, ix, w, ids)
        # Compare exactly with the same reduction in the unfused program.
        # Julia's allocating sum(abs2, ...) can round the final total differently.
        @test v == v0
        @test isapprox(v, expected; rtol = 8eps(Float64))
        @test g == g0
        if size(ids) == (3, 3)
            @test b == 0
        end
    end
    # Keep the last index of each column intact and change an interior one.
    changed = copy(ids)
    changed[2,2] = 2
    for ii in (ids, changed, shifted(3,[3,0,1]), reverse(ids), fill(2,3,3), ids)
        check(x, ix, w, ii)
        check(x .+ 0.25, reverse(ix), w[1:1,:], ii)
    end
    bad = copy(ids)
    bad[2,2] = -1
    @test_throws BoundsError k(x, ix, w, bad)
    # Inspect the actual prepared program. Its fallback must reject an
    # invalid interior index even when the last index still looks regular.
    f, caches, constants, ops, stmts, _ =
        ReactiveKernels._ad_na_program(k, 1, (x, ix, w, ids))
    calls = Set{GlobalRef}()
    ReactiveKernels._index_run_visit(Expr(:block, stmts...)) do ex
        ex.head === :call && first(ex.args) isa GlobalRef && push!(calls, first(ex.args))
    end
    @test GlobalRef(ReactiveKernels, :_fill_scan_columns!) in calls
    @test GlobalRef(ReactiveKernels, :_sum_shifted_columns!) in calls
    driver = ReactiveKernels._ad_na_cache_driver(k.cache_apply)
    @test_throws BoundsError f(constants, ops, caches, driver, x, ix, w, bad)
    for m in (1, 0, 7)
        check(x, fill(2, m, 2), ones(m, 3), shifted(m, [0,1,2]))
    end
    check(x, ix[:,1:0], w[:,1:1], shifted(3,[1]))
end
