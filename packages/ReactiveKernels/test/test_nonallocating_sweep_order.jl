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
    @testset "recover the original steps from wide sweep tables" begin
        # Julia 1.10 overflowed in inference of the tuple slices before
        # starting the derivative. Widen the unused tail of this sweep so
        # the same ordered program must still run over its original slots.
        RK = ReactiveKernels
        ops, caches = Any[k.callables...], Any[k.caches...]
        for i in 1:2340
            push!(ops, isodd(i) ? identity : nothing)
            push!(caches, isodd(i) ? Ref(0.0) : nothing)
        end
        wide = RK._nonallocating_kernel(Nothing, k.f, k.constants, Tuple(ops),
            Tuple(caches), k.cache_apply, k.inputs, k.outputs, k.plan, k.ast)
        info = only(code_typed(RK._ad_na_ordered, Tuple{typeof(wide)}; optimize=false))
        @test info.first isa Core.CodeInfo
        ordered = RK._ad_na_ordered(wide)
        n = k.f.steps
        @test ordered.callables === k.callables[1:n]
        @test ordered.caches === k.caches[1:n]
        @test ordered(x, ix, ones(3, 3)) == k(x, ix, ones(3, 3))
    end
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
    # A new operation table must not recompile the column search. Both
    # programs have a sweep, but one has a separate broadcast operand.
    column_specializations() = map((ReactiveKernels._ad_ordered_columns!,
                                    ReactiveKernels._column_chain!)) do f
        sum(method -> count(!isnothing, Base.specializations(method)), methods(f))
    end
    @test typeof(ke.callables) !== typeof(kb.callables)
    before = column_specializations()
    @test all(>(0), before)
    rb = prepare_ad(kb, backend, m, copy(m), copy(m); active = :x,
                    type_stability = :error, type_stability_level = :all)
    @test column_specializations() == before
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
    # The buffers serve all these shapes. But a call at another shape that
    # allocates for any reason makes the next one renew (`_ad_renew!`), and on
    # Julia 1.12 a C callback allocates in its first call after a definition,
    # Enzyme's `enter_overwrites_behind` here. Make that call at the prepared
    # shape, which counts nothing.
    ad_value_and_gradient!(r, similar(w), copy(w), w)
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
    # The score in the number type of its input. `scale` is apart from the
    # entries of `x` that `ix` gathers.
    function formula(scale, x, ix, w, ids, pad)
        u = cumprod(1 .- x[ix]; dims = 2)
        t = hcat(ones(size(u, 1)), cumprod(1 .- scale .* u; dims = 2)) .* w
        sum(abs2, vec(sum(vcat(vec(t), pad)[ids]; dims = 2)) .+ 0.125)
    end
    # The slopes from the formula alone, in 256 bits, and the size of the terms
    # that each one adds up. With entries of `x` between 0 and 1, as here, and
    # positive weights and padding, the terms of a part have one sign: none cancel.
    function reference(x, ix, w, ids)
        y, h = big.(x), big(2.0)^-80
        slope(f) = (f(h) - f(-h)) / 2h
        parts(w, pad) = hcat(
            [slope(d -> formula(y[1], y .+ d .* (eachindex(y) .== i), ix, w, ids, pad))
             for i in eachindex(y)],
            [i == 1 ? slope(d -> formula(y[1] + d, y, ix, w, ids, pad)) : big(0.0)
             for i in eachindex(y)])
        vec(sum(parts(w, -0.5); dims = 2)), vec(sum(abs, parts(abs.(w), 0.5); dims = 2))
    end
    function check(x, ix, w, ids)
        expected = formula(x[1], x, ix, w, ids, -0.5)
        v, g, b = run_one(r, x, ix, w, ids)
        v0, g0, _ = run_one(ref, x, ix, w, ids)
        # Compare exactly with the same reduction in the unfused program.
        # Julia's allocating sum(abs2, ...) can round the final total differently.
        @test v == v0
        @test isapprox(v, expected; rtol = 8eps(Float64))
        exact, terms = reference(x, ix, w, ids)
        near(a, b) = all(abs.(a .- b) .<= 4eps() .* terms)
        # The compiler may round a product and the subtraction after it once or
        # twice, and on Julia 1.12.7 it does not do the same in both programs.
        # This moves a slope by a fraction of the size of its terms, at most 0.21
        # eps in a trial. Where the terms cancel, that is hundreds of units in
        # the slope's own last place. A slope without terms must be equal.
        @test near(g, g0)
        # Neither program is the reference. Both are within 0.5 eps of the terms'
        # size; another correct order of rounding was off by 1.4, so 4 may pass.
        @test near(g, exact)
        @test near(g0, exact)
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
    # The fused call also takes the reduction output, padding and indices.
    fused = Expr[]
    ReactiveKernels._index_run_visit(Expr(:block, stmts...)) do ex
        ex.head === :call && first(ex.args) == GlobalRef(ReactiveKernels, :_fill_scan_columns!) &&
            push!(fused, ex)
    end
    @test length(only(fused).args) == 7
    @test last(only(fused).args) === :ids
    driver = ReactiveKernels._ad_na_cache_driver(k.cache_apply)
    @test_throws BoundsError f(constants, ops, caches, driver, x, ix, w, bad)
    for m in (1, 0, 7)
        check(x, fill(2, m, 2), ones(m, 3), shifted(m, [0,1,2]))
    end
    check(x, ix[:,1:0], w[:,1:1], shifted(3,[1]))
    # A mutable table with consecutive prefixes, arbitrary ends, and then
    # an interior change. Both gather and shift must be checked each call.
    win = [1 2; 2 3; 3 4]
    check(x, win, w, ids)
    win[2, 2] = 1
    check(x, win, w, ids)
    win[2, 2] = 5
    @test_throws BoundsError f(constants, ops, caches, driver, x, win, w, ids)
    win[2, 2] = 3
    win[3, 2] = 2
    check(x, win, w, ids)
    ids[2, 2] = 9
    check(x, win, w, ids)
    ids[2, 2] = 4
    check(x, win, w, ids)
    # Alternate odd and even widths on one prepared call and compare
    # every gradient component with the original ordered operations.
    for n in (1, 3, 6, 9, 2)
        ii = [min(i + j - 1, length(x)) for i in 1:3, j in 1:n]
        weights = [sin(i + 3j) for i in 1:3, j in 1:n+1]
        shifts = shifted(3, [mod(j, 4) for j in 0:n])
        check(x, ii, weights, shifts)
        ii[2, 1] = ii[1, 1]
        check(reverse(x), ii, weights, shifts)
    end
end

@testset "the shifted-column check accepts exactly the documented tables" begin
    # Each column holds s copies of the appended scalar's index, then rows
    # 1:m-s of the same column of the source matrix, for some s in 0:m.
    function regular(I, m, n)
        pad = m * n + 1
        all(j -> any(s -> all(i -> I[i, j] == (i <= s ? pad : (j - 1) * m + i - s), 1:m), 0:m), 1:n)
    end
    check = ReactiveKernels._shifted_columns
    column = ReactiveKernels._LinearColumn
    for (m, n) in ((2, 1), (3, 4), (5, 3), (8, 6))
        x = zeros(m, n)
        out = zeros(m, 1)
        pad = m * n + 1
        tables = Matrix{Int}[]
        for t in 1:60
            shifts = [Int(hash((t, m, j)) % (m + 1)) for j in 1:n]
            I = [i <= s ? pad : (j - 1) * m + i - s for i in 1:m, (j, s) in enumerate(shifts)]
            push!(tables, copy(I))
            k = Int(hash((t, :entry)) % (m * n)) + 1
            for v in (I[k] - 1, I[k] + 1, pad, 0, -1, typemin(Int), typemax(Int), pad + 1)
                J = copy(I)
                J[k] = v
                push!(tables, J)
            end
        end
        for I in tables
            @test check(out, column(x), 0.0, I) == regular(I, m, n)
        end
        # Shapes the summed call cannot take.
        I = first(tables)
        @test !check(zeros(m + 1, 1), column(x), 0.0, I)
        @test !check(out, column(zeros(m, n + 1)), 0.0, I)
        @test !check(out, column(x), 0.0, I[:, 1:n-1])
    end
    @test !check(zeros(1, 1), column(zeros(1, 2)), 0.0, [1 2])
end

@testset "checked contiguous columns retain runtime loops" begin
    function inspect(m, n)
        x = zeros(m)
        ix = [min(i + j - 1, m) for i in 1:m, j in 1:n]
        g = ReactiveKernels._IndexGather(x, ix)
        buf = zeros(m, n)
        @test ReactiveKernels._gather_prefix(g, buf) == m - n + 1
        ix[2, 1] = 1
        @test ReactiveKernels._gather_prefix(g, buf) == 0
        ix[2, 1] = 2
        u = ReactiveKernels._SweepScan(Base.mul_prod, Base.Broadcast.broadcasted(-, 1, g))
        bc = Base.Broadcast.broadcasted(*, u, ones(m, n))
        dest, out = zeros(m, n), zeros(m, 1)
        ids = reshape(collect(1:m*n), m, n)
        args = (dest, (buf,), bc, out, 0.0, ids)
        fillcols = ReactiveKernels._fill_scan_columns!
        @test fillcols(args...)
        @test all(==(n), out)
        ir = only(code_lowered(fillcols, typeof(args))).code
        backs = [i for (i, stmt) in pairs(ir) if stmt isa Core.GotoNode && stmt.label < i]
        @test !isempty(backs)
        (typeof(args), length(ir), backs)
    end
    @test inspect(3, 2) == inspect(295, 27)
end

@testset "the first of two dependent scans uses two columns" begin
    function inspect(m, n)
        x = collect(range(0.03, 0.12; length=m))
        ix = [min(i + j - 1, m) for i in 1:m, j in 1:n]
        g = ReactiveKernels._IndexGather(x, ix)
        bc = Base.Broadcast.broadcasted
        u = ReactiveKernels._SweepScan(Base.mul_prod, bc(-, 1, g))
        v = ReactiveKernels._SweepScan(Base.mul_prod, bc(-, 1, bc(*, 0.1, u)))
        t = ReactiveKernels._SweepHcat(ones(m), v)
        a = fill(2.0, m)
        b = reshape([0.3j for j in 1:n+1], 1, n+1)
        w = bc(*, bc(*, a, t), b)
        first_scan, second_scan = fill(NaN, m, n), fill(NaN, m, n)
        dest, out = fill(NaN, m, n+1), zeros(m, 1)
        ids = [i < j ? length(dest)+1 : i + (j-1)*(m-1) for i in 1:m, j in 1:n+1]
        args = (dest, (first_scan, second_scan), w, out, 0.0, ids)
        fillcols = ReactiveKernels._fill_scan_columns!
        @test fillcols(args...)
        expected = cumprod(1 .- x[ix]; dims=2)
        p = cumprod(1 .- 0.1 .* expected; dims=2)
        # Odd and even columns alternate. Poison outside the active slots
        # distinguishes reuse from writing all of the first scan.
        @test first_scan[:, isodd(n) ? 1 : 2] == expected[:, end]
        if n > 1
            @test first_scan[:, isodd(n) ? 2 : 1] == expected[:, end-1]
        end
        @test all(isnan, view(first_scan, :, 3:n))
        @test second_scan == p
        weighted = (a .* hcat(ones(m), p)) .* b
        @test out == sum(vcat(vec(weighted), 0.0)[ids]; dims=2)
        ir = only(code_lowered(fillcols, typeof(args))).code
        backs = [i for (i, stmt) in pairs(ir) if stmt isa Core.GotoNode && stmt.label < i]
        @test !isempty(backs)
        (typeof(args), length(ir), backs)
    end
    shape = inspect(3, 2)
    for (m, n) in ((3, 1), (4, 7), (9, 8), (295, 27), (295, 42))
        @test inspect(m, n) == shape
    end
end

@testset "shifted sums preserve both axes of broadcast weights" begin
    spec = @kernel weighted_scan(x::Vector{Float64}, ix::Matrix{Int}, a::Vector{Float64},
                                  b::Matrix{Float64}, ids::Matrix{Int}) = begin
        scale = x[1]
        u = cumprod(1 .- x[ix]; dims = 2)
        p = hcat(ones(size(u, 1)), cumprod(1 .- scale .* u; dims = 2))
        t = (a .* p) .* b
        z = vec(sum(vcat(vec(t), 0.0)[ids]; dims = 2)) .+ 0.125
        score = sum(abs2, z)
    end
    x = [0.2, 0.3, 0.4, 0.5]
    ix = [1 2; 2 3; 3 4; 4 4]
    a = [1.0, -0.5, 0.2, 3.0]
    b = [0.1 0.2 0.3]
    ids = [1 13 13; 2 5 13; 3 6 9; 4 7 10]
    k = prepare_nonallocating(spec; have=(:x,:ix,:a,:b,:ids), want=:score)
    prep(kernel) = prepare_ad(kernel, AutoEnzyme(mode=Enzyme.Reverse), x, ix, a, b, ids;
                              active=:x, type_stability=:error, type_stability_level=:all)
    r = prep(k)
    ref = prep(ReactiveKernels._ad_na_ordered(deepcopy(k)))
    function check(a, b, ids)
        g, g0 = similar(x), similar(x)
        v, _ = ad_value_and_gradient!(r, g, x, ix, a, b, ids)
        v0, _ = ad_value_and_gradient!(ref, g0, x, ix, a, b, ids)
        @test isequal(v, v0)
        @test isequal(g, g0)
        @test (@allocated ad_value_and_gradient!(r, g, x, ix, a, b, ids)) == 0
    end
    check(a, b, ids)
    check(a[1:1], b, ids)
    check(a, repeat(b, 4, 1), ids)
    check(a, b[:, 1:1], ids)
    check(a, b, reverse(ids))
    # No selected output reads the last column. Its broadcast still runs.
    padded = copy(ids)
    padded[:, end] .= 13
    check(a, [0.1 0.2 Inf], padded)
    check(a, b, ids)
end

@testset "a vector beside a broadcast in a scanned hcat is type stable" begin
    # `hcat(v, 1 .- scale .* u)` passes the hcat a vector and a lazy
    # broadcast. The program calls `_SweepHcat`'s constructor for them without
    # inlining it, so the constructor must be compiled for its pieces' types
    # (snag `sweephcat-stabil-e4d231a2`).
    spec = @kernel vector_hcat_scan(x::Vector{Float64}, ix::Matrix{Int}, v::Vector{Float64},
                                    w::Matrix{Float64}) = begin
        scale = x[1]
        u = cumprod(x[ix]; dims = 2)
        c = cumprod(hcat(v, 1 .- scale .* u); dims = 2)
        score = sum(c .* w)
    end
    x = [0.11, 0.2, 0.3, 0.4]
    ix = [1 2; 2 3; 3 4]
    v = [2.0, 3.0, 5.0]
    w = reshape(sin.(1:9), 3, 3)
    strict = (; type_stability = :error, type_stability_level = :all)
    k = prepare_nonallocating(spec; have = (:x, :ix, :v, :w), want = :score, strict...)
    @test count(op -> op isa ReactiveKernels._SweepStep, called_ops(k)) == 1
    expected = sum(cumprod(hcat(v, 1 .- x[1] .* cumprod(x[ix]; dims = 2)); dims = 2) .* w)
    primal_bytes(k, x, ix, v, w) = (k(x, ix, v, w); @allocated k(x, ix, v, w))
    @test k(x, ix, v, w) ≈ expected
    @test primal_bytes(k, x, ix, v, w) == 0
    prep(kernel) = prepare_ad(kernel, AutoEnzyme(mode = Enzyme.Reverse), x, ix, v, w;
                              active = :x, strict...)
    r = prep(k)
    ref = prep(ReactiveKernels._ad_na_ordered(deepcopy(k)))
    function gradient(r, x, ix, v, w)
        g = similar(x)
        value, _ = ad_value_and_gradient!(r, g, x, ix, v, w)
        value, g, @allocated ad_value_and_gradient!(r, g, x, ix, v, w)
    end
    fused = gradient(r, x, ix, v, w)
    ordered = gradient(ref, x, ix, v, w)
    @test fused[1] ≈ ordered[1] ≈ expected
    @test fused[2] ≈ ordered[2]
    @test fused[3] == 0
end

module NestedScans
using Test, ReactiveKernels, MutatingFunctions, DifferentiationInterface
import Enzyme
const RK = ReactiveKernels
const Ext = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt)
const backend = AutoEnzyme(mode=Enzyme.Reverse)
nested(slots) = only(c[] for c in slots if c isa Base.RefValue && c[] isa Ext._NestedPlateCache)
strict(k, args) = prepare_ad(k, backend, args...; active=:x, type_stability=:error,
                              type_stability_level=:all)
function hascall(k, name)
    calls = Set{GlobalRef}()
    RK._index_run_visit(k.ast) do ex
        ex.head === :call && first(ex.args) isa GlobalRef && push!(calls, first(ex.args))
    end
    GlobalRef(RK, name) in calls
end
function score_rows(rows)
    total = 0.0
    for row in rows, t in row
        total += t
    end
    total
end

@testset "a separate cell scan call receives its scalars by value" begin
    gathered = RK._SweepScan(*, [0.5 0.25; 0.75 1.0])
    inner = Base.Broadcast.instantiate(Base.broadcasted(-, 1, Base.broadcasted(*, 0.5, gathered)))
    lazy = RK._SweepHcat(ones(2), RK._SweepScan(*, inner))
    @test RK._cell_scalars(lazy) === (0.5,)
    y, rest = RK._cell_rebuild(lazy, (0.25,))
    @test typeof(y) === typeof(lazy) && rest === ()
    @test RK._cell_scalars(y) === (0.25,)
    @test y.pieces[1] === lazy.pieces[1]
    @test y.pieces[2].arg.args[2].args[2] === gathered
    @test y.pieces[2].arg.axes === inner.axes
    @test RK._cell_scalars((1, true, 2.0f0)) === ()
    @test RK._cell_scalars_all((1, true, 2.0f0)) === (2.0f0,)
end
@kernel gather(x, indices, weights) = begin
    rows = plate(indices, weights) do ix, w
        u = cumsum(x[ix]; dims=2)
        p = hcat(ones(size(u,1)), u)
        p .* w
    end
    score = score_rows(rows)
end
@kernel shifted(x, indices, weights, tables) = begin
    scale = x[1]
    rows = plate(indices, weights, tables) do ix, w, ids
        u = cumprod(1 .- x[ix]; dims=2)
        p = hcat(ones(size(u,1)), cumprod(1 .- scale .* u; dims=2))
        t = p .* w
        vec(sum(vcat(vec(t), -0.5)[ids]; dims=2)) .+ 0.125
    end
    terms = plate(rows) do row
        sum(abs2, row)
    end
    score = sum(terms)
end

# Compare the same prepared plate loop and buffer history, changing only
# its cell body. Direct reverse always starts from fresh storage.
ordered_slot(slot) = slot
function ordered_slot(slot::Base.RefValue{<:Ext._NestedPlateCache{W}}) where {W}
    c = slot[]
    Ref(Ext._NestedPlateCache{W}(RK._ad_na_ordered(c.kernel), similar(c.result, 0)))
end
function reference(k, args)
    slots = map(ordered_slot, deepcopy(k.caches))
    strict(Ext._nested_plate_kernel(k, slots), args)
end

function check(k, r, ref, args)
    original = deepcopy(args)
    x = first(args)
    expected = similar(x)
    value, _ = ad_value_and_gradient!(ref, expected, args...)
    g = similar(x)
    v, _ = ad_value_and_gradient!(r, g, args...)
    @test v == value
    if length(args[2]) > 1
        # The cells share one scalar, `x[1]`. The scan call of a cell adds up
        # that cell's terms first, so only this entry can differ from the
        # ordered steps, and only by rounding.
        @test g[2:end] == expected[2:end]
        @test g[1] ≈ expected[1] rtol = 1e-14
    else
        @test g == expected
    end
    @test k(args...) ≈ value
    @test original == args
    g
end

function table(m, n)
    [i < j ? m*n+1 : (j-1)*m+i-j+1 for i in 1:m, j in 1:n]
end

# Both running products in shifted have the shape of the cell's index
# matrix. Distinct tables alone don't show that the scans can reuse them.
function scan_buffers(cell, indices)
    steps = findall(op -> op isa RK._AccumulateStep, cell.kernel.callables)
    @test length(steps) == 2
    buffers = [t.caches[j][] for t in cell.tables, j in steps]
    for i in eachindex(indices), j in axes(buffers, 2)
        @test buffers[i, j] isa Matrix && size(buffers[i, j]) == size(indices[i])
    end
    buffers
end

@testset "plate scan with repeated inputs" begin
    x = [0.25,-0.25,-0.25,-0.25]
    ix = [2 1; 1 3; 4 1]
    a = (x, [ix], [zeros(3,3)])
    k = prepare_nonallocating(gather, a...; have=(:x, :indices, :weights), want=:score)
    r = strict(k, a)
    ref = reference(k, a)
    owned = nested(last(r.external_values).data)
    @test hascall(owned.kernel, :_cell_fill_scan_columns!)
    for (large, residual) in ((1e16, 1.0), (1e308, 1e308))
        w = hcat(zeros(3,2), [-large,residual,large])
        @test check(k, r, ref, (x,[ix],[w])) == [residual,-large,residual,large]
    end
    # The scan output expands along the rows of the following broadcast.
    w = [0.0 0.0 -1e16; 0.0 0.0 1.0; 0.0 0.0 1e16]
    check(k, r, ref, (x,[[1 2]],[w]))
    check(k, r, ref, (x,[ix],[w]))
end

@testset "plate scan, shifted sums and runtime shape changes" begin
    x = [0.2,0.3,0.4,0.5]
    ix = [2 3; 3 2; 4 2]
    w = reshape(sin.(1:9),3,3)
    ids = table(3,3)
    a = (x, [ix], [w], [ids])
    have = (:x, :indices, :weights, :tables)
    k = prepare_nonallocating(shifted, a...; have, want=:score)
    r = strict(k, a)
    ref = reference(k, a)
    owned = nested(last(r.external_values).data)
    @test hascall(owned.kernel, :_cell_fill_scan_columns!)
    @test hascall(owned.kernel, :_cell_sum_shifted_columns!)
    ordered = nested(last(ref.external_values).data)
    @test !hascall(ordered.kernel, :_cell_fill_scan_columns!)
    @test !hascall(ordered.kernel, :_cell_sum_shifted_columns!)
    check(k, r, ref, a)
    check(k, r, ref, a)
    # Both the concatenation and gather are still available to the fallback.
    # Their contents stay untouched on the guarded path.
    buffers = only(owned.tables).caches
    cat = findfirst(op -> op isa RK._ConcatenateStep, owned.kernel.callables)
    take = findfirst(op -> op isa RK._GatherStep, owned.kernel.callables)
    h, g = buffers[cat][], buffers[take][]
    fill!(h, NaN)
    fill!(g, NaN)
    check(k, r, ref, (x .+ 0.25, [reverse(ix)], [w[1:1,:]], [ids]))
    @test only(owned.tables).caches[cat][] === h
    @test only(owned.tables).caches[take][] === g
    @test all(isnan, h) && all(isnan, g)
    changed = copy(ids)
    changed[2,2] = 2
    check(k, r, ref, (x,[ix],[w],[changed]))
    @test all(isnan, h) && all(isfinite, g)
    check(k, r, ref, (x,[ix],[w],[fill(2,3,3)]))
    check(k, r, ref, a)
    bad = copy(ids)
    bad[2,2] = -1
    f, caches, constants, ops, _, _ = RK._ad_na_program(k, 1, a)
    driver = RK._ad_na_cache_driver(k.cache_apply)
    f(constants, ops, caches, driver, a...)
    @test_throws BoundsError f(constants, ops, caches, driver, x, [ix], [w], [bad])
    b = (x, [ix, ix[:,1:1], ix, ix[1:0,:]], [w, w[:,1:2], -w, w[1:0,:]],
         [ids, table(3,2), ids, table(0,3)])
    check(k, r, ref, b)
    check(k, r, ref, b)
    owned = nested(last(r.external_values).data)
    @test owned.tables[1] === owned.tables[3]
    @test owned.tables[1] !== owned.tables[2]
    scans = scan_buffers(owned, b[2])
    primal = nested(k.caches)
    @test all(!(slot isa Base.RefValue) || slot !== primal.kernel.caches[i]
              for (i,slot) in pairs(owned.kernel.caches))
    @test all(owned.result[i] !== primal.result[i] for i in eachindex(b[2]))
    snapshots = deepcopy((owned.result, scans))
    k(x .+ 0.5, Base.tail(b)...)
    @test isequal(snapshots, (owned.result, scans))
    check(k, r, ref, b)
    @test all(scans .=== scan_buffers(nested(last(r.external_values).data), b[2]))
    check(k, r, ref, (x,[ix[:,1:0]],[w[:,1:1]],[table(3,1)]))
    check(k, r, ref, (x,[ix[1:1,:]],[w[1:1,:]],[table(1,3)]))
    check(k, r, ref, (x,Matrix{Int}[],Matrix{Float64}[],Matrix{Int}[]))
    check(k, r, ref, a)

    # A cancellation in the scale adjoint of a single cell, with terms -0.375,
    # 3A and -3A. Ordinary reverse rounds their sum to zero. Adding 3A and -3A
    # first gives -0.375, which a separate scan call that read `scale` from
    # its lazy operand returned under --check-bounds=yes.
    A = 2.0^54
    heavy = [0.0 -4A 0.375; 4A -3A 0.0; 3A 0.0 0.0]
    @test check(k, r, ref, (zeros(4), [ix], [heavy], [ids])) == zeros(4)
    check(k, r, ref, a)

    # Neither the cell count nor the length of any result changes here.
    # Only the middle cell changes its internal scan width.
    same = (fill(0.5, 4), fill(ix, 3), fill(ones(3,3), 3), fill(ids, 3))
    changed_width = (first(same), [ix, ix[:,1:1], ix],
                     [ones(3,3), ones(3,2), ones(3,3)], [ids, table(3,2), ids])
    check(k, r, ref, same)
    owned = nested(last(r.external_values).data)
    @test owned.tables[1] === owned.tables[2]
    # Cells that share one workspace run the scans in column loops too. The
    # concatenation's buffer, which only the ordered steps write, stays as it is.
    @test !hascall(owned.kernel, :_fill_scan_columns!)
    shared = owned.tables[1].caches[cat][]
    fill!(shared, NaN)
    check(k, r, ref, same)
    @test owned.tables[1].caches[cat][] === shared && all(isnan, shared)
    seeded = [slot[] for slot in owned.tables[1].caches
              if slot isa Base.RefValue && slot[] isa Array]
    sizes = size.(seeded)
    check(k, r, ref, changed_width)
    @test size.(seeded) == sizes
    check(k, r, ref, changed_width)
    primal, owned = nested(k.caches), nested(last(r.external_values).data)
    for cell in (primal, owned)
        @test cell.tables[1] === cell.tables[3]
        @test cell.tables[1] !== cell.tables[2]
    end
    workspaces = owned.tables
    scans = scan_buffers(owned, changed_width[2])
    check(k, r, ref, changed_width)
    owned = nested(last(r.external_values).data)
    @test workspaces === owned.tables
    @test all(scans .=== scan_buffers(owned, changed_width[2]))

    # The guarded sum skips its padded column and gather. Their previous
    # sizes must not keep the middle cell separate once the widths agree.
    narrow = [slot[] for slot in owned.tables[2].caches
              if slot isa Base.RefValue && slot[] isa Array]
    sizes = size.(narrow)
    check(k, r, ref, same)
    @test size.(narrow) == sizes
    for cell in (nested(k.caches), nested(last(r.external_values).data))
        @test cell.tables[1] === cell.tables[2] === cell.tables[3]
    end

    # Rebinding the same template must reuse the program but own its buffers.
    function bound_cell(args)
        input, indices, weights, tables = args
        bound = (; indices, weights, tables)
        # Select the array output so partial evaluation keeps the plate.
        prepared = prepare(shifted; have, want=:rows, bound)
        kernel = prepare_nonallocating(prepared, input)
        _, slots, _, _, _, _ = RK._ad_na_program(kernel, 1, (input,))
        nested(slots)
    end
    small, ragged = bound_cell(a), bound_cell(b)
    @test hascall(ragged.kernel, :_cell_fill_scan_columns!)
    @test hascall(ragged.kernel, :_cell_sum_shifted_columns!)
    @test typeof(small.kernel.f) === typeof(ragged.kernel.f)
    @test small.result !== ragged.result
end
end
