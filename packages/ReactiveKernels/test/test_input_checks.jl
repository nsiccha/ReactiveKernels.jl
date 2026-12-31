module InputCheckTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test
const RK = ReactiveKernels

# A packed vector whose blocks start where data says: `a` is `x[1:n]` and `b`
# the coordinate after it, as ReactiveKernelsPPL reads a binding's positions.
# Without a check, a longer `x` is read at these positions and a shorter one
# fails at whichever read passes its end (snag `rk-prepared-cut-0e0b98ed`).
input_check_length(x, total) = (length(x) == total ||
    throw(DimensionMismatch("packed length $(length(x)) ≠ total $total")); nothing)

@kernel _input_check_blocks(x::AbstractVector{Float64}, n::Int) = begin
    stop::Int = n + 1
    a = view(x, 1:n)
    b = x[stop]
    total = sum(a) + 10 * b
end
RK.input_check!(_input_check_blocks, :x, input_check_length, :x, :stop)

@testset "an input check runs at every cut's entry" begin
    spec = _input_check_blocks
    x3, x4 = [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]
    refused = "packed length"
    # Bound data: the total is computed when the data is bound.
    cut = prepare(spec; have = (:x, :n), want = :total, bound = (; n = 2))
    @test cut(x3) == 33.0
    @test_throws refused cut(x4)
    @test_throws refused cut(x3[1:2])
    @test occursin("_input_check(", string(code_expr(cut)))
    @test occursin("input_check_length", string(code_expr(cut)))
    # Live data: the cut computes the total, which it does not return.
    live = prepare(spec; have = (:x, :n), want = :total)
    @test live(x3, 2) == 33.0
    @test_throws refused live(x4, 2)
    @test live(x4, 3) == 46.0
    # A cut that does not read the input runs no check.
    size_only = prepare(spec; have = (:x, :n), want = :stop)
    @test size_only(x4, 2) == 3
    @test !occursin("input_check_length", string(code_expr(size_only)))
    # Each lane of a vectorized cut.
    lanes = vectorize(cut; batched = :x)
    @test lanes(hcat(x3, 2x3)) == [33.0, 66.0]
    @test_throws refused lanes(hcat(x4, x4))
    # The primal of a derivative operator. A non-allocating kernel's check is
    # tested with MutatingFunctions, in `test_nonallocating.jl`.
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), x3; active = :x)
    value, gradient = ad_value_and_gradient(ad, x3)
    @test value == 33.0 && gradient == [1.0, 1.0, 10.0]
    @test_throws refused ad_value_and_gradient(ad, x4)
end

# Enzyme never inlines `_input_check`, which it treats as constant, so a
# gradient calls it as a compiled method. Each compiled method is specialized
# on the check's arguments. An unspecialized `Vararg` method was a generic call
# through the boxed calling convention, 10 to 14 ns on every gradient of a
# small model (snag `packed-point-inp-ce5df38b`).
@testset "a gradient calls the input check specialized" begin
    x3 = [1.0, 2.0, 3.0]
    cut = prepare(_input_check_blocks; have = (:x, :n), want = :total, bound = (; n = 2))
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), x3; active = :x)
    @test ad_value_and_gradient(ad, x3) == (33.0, [1.0, 1.0, 10.0])
    compiled = [Base.unwrap_unionall(mi.specTypes)
        for m in methods(RK._input_check) for mi in Base.specializations(m) if mi !== nothing]
    @test !isempty(compiled)
    @test !any(T -> Base.isvarargtype(last(T.parameters)), compiled)
end

# Kernels derived from a checked one keep its check on the same value.
@kernel _input_check_summary(total) = begin
    doubled = 2 * total
end
@kernel _input_check_caller(v::AbstractVector{Float64}, m::Int) = begin
    t = _input_check_blocks(v, m)
    halved = t / 2
end

@testset "derived kernels keep the check" begin
    x3, x4 = [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]
    refused = "packed length"
    composed = compose(_input_check_blocks, _input_check_summary)
    cut = prepare(composed; have = (:x, :n), want = :doubled, bound = (; n = 2))
    @test cut(x3) == 66.0
    @test_throws refused cut(x4)
    renamed = RK.rename(_input_check_blocks, :x => :y)
    cut = prepare(renamed; have = (:y, :n), want = :total, bound = (; n = 2))
    @test cut(x3) == 33.0
    @test_throws refused cut(x4)
    # A call of the kernel inside another checks the caller's argument.
    cut = prepare(_input_check_caller; have = (:v, :m), want = :halved, bound = (; m = 2))
    @test cut(x3) == 16.5
    @test_throws refused cut(x4)
    # The checked kernel itself is unchanged.
    @test length(_input_check_blocks.graph.checks) == 1
end

# A bound size that only the check reads. The bound range and record leave the
# plate's operands (its cells read their cached invariants), and the work only
# they needed leaves the plan; the size the check names stays (todo `0r7gp8k`).
input_check_size(x, n) = (length(x) == n ||
    throw(DimensionMismatch("length $(length(x)) ≠ $n")); nothing)
@kernel _input_check_window(x, n, window, settings) = begin
    selected = view(x, window)
    y = plate(selected) do value
        settings.gain * value + settings.offset
    end
    return y
end
RK.input_check!(_input_check_window, :x, input_check_size, :x, :n)

@testset "a bound size only the check reads" begin
    have = (:x, :n, :window, :settings)
    cache = PreparationCache()
    for n in (0, 3, 17)
        bound = (; n, window = 1:n, settings = (; gain = 2.0, offset = 0.1))
        fresh = prepare(_input_check_window; have, want = :y, bound)
        @test occursin("input_check_size", string(code_expr(fresh)))
        # A cached preparation rebinds the size with the other constants.
        cached = prepare!(cache, _input_check_window; have, want = :y, bound)
        for cut in (fresh, cached)
            x = collect(1.0:n)
            @test cut(x) == 2.0 .* x .+ 0.1
            @test_throws DimensionMismatch cut(ones(n + 1))
            n > 0 && @test_throws DimensionMismatch cut(ones(n - 1))
        end
    end
end

# A check of an input that is bound itself. A plan divided by its bound data ran it only
# where the bound part read the input and knew every argument: elsewhere it was
# dropped without a message.
input_check_rows(X, n) = (size(X, 1) == n ||
    throw(DimensionMismatch("rows $(size(X, 1)) ≠ $n")); nothing)
# Only the call reads `X`.
@kernel _input_check_product(X::Matrix{Float64}, n::Int, b::Vector{Float64}) = begin
    y = sum(X * b)
end
RK.input_check!(_input_check_product, :X, input_check_rows, :X, :n)
# The binding reads `X`, and the size is computed from data.
@kernel _input_check_column(X::Matrix{Float64}, m::Int, b::Vector{Float64}) = begin
    n::Int = m + 1
    s = sum(X)
    y = s * b[1]
end
RK.input_check!(_input_check_column, :X, input_check_rows, :X, :n)
# Cells whose branches a binding divides into groups.
@kernel _input_check_cells(X::Matrix{Float64}, n::Int, b::Vector{Float64}) = begin
    cells = plate(1:3) do i
        X[i, 1] > 1.5 ? X[i, 1] * b[1] : X[i, 2] - b[2]
    end
    y = sum(cells)
end
RK.input_check!(_input_check_cells, :X, input_check_rows, :X, :n)

@testset "the check of a bound input runs, whichever inputs are bound" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    specs = ((_input_check_product, :n, 3, sum(X * b)), (_input_check_column, :m, 2, sum(X) * b[1]),
             (_input_check_cells, :n, 3, 3.0 + 4.0 + 6.0))
    tried = 0
    for (spec, size_name, right, expected) in specs, bits in 0:7, cache in (nothing, PreparationCache())
        have = (:X, size_name, :b)
        ports = Tuple(k for (i, k) in enumerate(have) if isodd(bits >> (i - 1)))
        value(size) = NamedTuple{have}((X, size, b))
        function run(size)
            bound = NamedTuple{ports}(value(size))
            live = Tuple(value(size)[k] for k in have if !(k in ports))
            kernel = cache === nothing ? prepare(spec; have, want = :y, bound) :
                prepare!(cache, spec; have, want = :y, bound)
            () -> kernel(live...)
        end
        @test run(right)() ≈ expected
        # The binding refuses what it can know, and the call the rest. A cached
        # preparation checks each of its bindings.
        if :X in ports && size_name in ports
            @test_throws DimensionMismatch run(right + 6)
        else
            @test_throws DimensionMismatch run(right + 6)()
        end
        @test run(right)() ≈ expected
        tried += 1
    end
    @test tried == 48

    checks(spec, bound, size_name = :n) = count("input_check_rows", string(code_expr(
        prepare(spec; have = (:X, size_name, :b), want = :y, bound))))
    for (spec, size_name, right, _) in specs
        @test checks(spec, NamedTuple{(:X, size_name)}((X, right)), size_name) == 0
        @test checks(spec, (; X), size_name) == 1
    end

    # The derivative and the batched kernel of a residual that runs the check.
    cut = prepare(_input_check_product; have = (:X, :n, :b), want = :y, bound = (; X))
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), 3, b; active = :b)
    value, gradient = ad_value_and_gradient(ad, 3, b)
    @test value ≈ sum(X * b) && gradient ≈ vec(sum(X; dims = 1))
    @test_throws DimensionMismatch ad_value_and_gradient(ad, 4, b)
    lanes = vectorize(cut; batched = :b)
    @test lanes(3, hcat(b, 2b)) ≈ [sum(X * b), 2sum(X * b)]
    @test_throws DimensionMismatch lanes(4, hcat(b, 2b))
end

# Work after the split that removed the check with the last reader of the input, or
# with the value that only the check reads.
input_check_same(X, u) = (size(X, 1) == length(u) ||
    throw(DimensionMismatch("rows $(size(X, 1)) ≠ $(length(u))")); nothing)
# A sum over rows that repeat runs once for each distinct row.
@kernel _input_check_repeats(y::Vector{Float64}, n::Int, mu::Float64) = begin
    cells = plate(y) do yi
        exp(yi * mu)
    end
    total = sum(cells)
end
RK.input_check!(_input_check_repeats, :y, input_check_rows, :y, :n)
# A plate that only another plate and the check read.
@kernel _input_check_fused(X::Matrix{Float64}, b::Vector{Float64}) = begin
    s = sum(X)
    u = plate(b) do bi
        2.0 * bi
    end
    w = plate(u) do ui
        exp(ui)
    end
    y = s * sum(w)
end
RK.input_check!(_input_check_fused, :X, input_check_same, :X, :u)
# A plate whose cells the binding knows if it takes one branch alone, and divides
# into groups if it takes both.
@kernel _input_check_folded(X::Matrix{Float64}, d::Vector{Float64}, t::Float64) = begin
    cells = plate(d) do di
        di > 0 ? log(di) : di * t
    end
    y = sum(X) * t + sum(cells)
end
RK.input_check!(_input_check_folded, :X, input_check_same, :X, :cells)

@testset "later rewrites of a divided plan keep the check" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    for y in (repeat([1.0, 2.0], 50), collect(range(-1.0, 1.0; length = 100)))
        cut = prepare(_input_check_repeats; have = (:y, :n, :mu), want = :total, bound = (; y))
        @test cut(100, 0.5) ≈ sum(exp.(0.5 .* y))
        @test_throws DimensionMismatch cut(99, 0.5)
    end
    cut = prepare(_input_check_fused; have = (:X, :b), want = :y, bound = (; X))
    @test cut([0.1, 0.2, 0.3]) ≈ sum(X) * sum(exp.(2 .* [0.1, 0.2, 0.3]))
    @test_throws DimensionMismatch cut([0.1, 0.2, 0.3, 0.4])
    for d in ([1.0, 2.0, 3.0], [1.0, -2.0, 3.0])
        folded(d) = prepare(_input_check_folded; have = (:X, :d, :t), want = :y, bound = (; X, d))(0.5)
        @test folded(d) ≈ sum(X) * 0.5 + sum(di > 0 ? log(di) : di * 0.5 for di in d)
        @test_throws DimensionMismatch folded([d; 4.0])
    end
end

@testset "lanes over the size check the shared input" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    for bound in ((; X), (;))
        given = isempty(bound) ? (X,) : ()
        cut = prepare(_input_check_product; have = (:X, :n, :b), want = :y, bound)
        lanes = vectorize(cut; batched = :n)
        @test lanes(given..., [3, 3], b) ≈ fill(sum(X * b), 2)
        @test_throws DimensionMismatch lanes(given..., [3, 9], b)
        # The size is computed in each lane, and no lane reads `X`.
        cut = prepare(_input_check_column; have = (:X, :m, :b), want = :y, bound)
        lanes = vectorize(cut; batched = (:m, :b))
        @test lanes(given..., [2, 2], hcat(b, 2b)) ≈ [sum(X) * b[1], 2sum(X) * b[1]]
        @test_throws DimensionMismatch lanes(given..., [2, 9], hcat(b, 2b))
    end
end

@testset "a stored reader of the input does not hide the check" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    function second(m)
        store = RK._DataValues(RK.kernel_graph(_input_check_column))
        bound = (; X, m)
        prepare(_input_check_column; have = (:X, :m, :n, :b), want = :y, bound, _data_cache = store)(3, b)
        prepare(_input_check_column; have = (:X, :m, :b), want = :y, bound, _data_cache = store)(b)
    end
    @test second(2) ≈ sum(X) * b[1]
    @test_throws DimensionMismatch second(9)
end

@testset "the parts of a partition check a shared input" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    function parts(m; bound, varying)
        cut = prepare(_input_check_column; have = (:X, :m, :b), want = :y, bound)
        split = RK._partition_shared_parts(cut.plan, (); varying)
        values = (; X, m, b)
        shared = prepare(split.prefix)((values[v.name] for v in split.prefix.have)...)
        known = Dict(zip((v.id for v in split.frontier), length(split.frontier) == 1 ? (shared,) : shared))
        prepare(split.residual)((get(() -> values[v.name], known, v.id) for v in split.residual.have)...)
    end
    for (bound, varying) in (((;), (:b,)), ((;), (:b, :m)), ((; X), (:b,)))
        @test parts(2; bound, varying) ≈ sum(X) * b[1]
        @test_throws DimensionMismatch parts(9; bound, varying)
    end
end

# Only the values computed from `X` alone read it.
@kernel _input_check_gram(X::Matrix{Float64}, n::Int, b::Vector{Float64}) = begin
    s = X' * X
    y = sum(s * b)
end
RK.input_check!(_input_check_gram, :X, input_check_rows, :X, :n)

@testset "the functions of a data split check the size they are given" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    for data in ((:X,), (:X, :n))
        split = RK.data_split(_input_check_gram; data, want = :y)
        @test !isempty(split.prepared)
        run(n) = prepare(split.varying)(X, n, b, prepare(split.data)((; X, n)[data]...))
        @test run(3) ≈ sum(X' * X * b)
        @test_throws DimensionMismatch run(9)
    end
end

@testset "a second binding settles the check" begin
    X, b = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    for kernel in (_input_check_product, _input_check_gram)
        first_cut = prepare(kernel; have = (:X, :n, :b), want = :y, bound = (; X)).plan
        n = only(v for v in first_cut.have if v.name === :n)
        @test occursin("input_check_rows", string(code_expr(prepare(first_cut))))
        both = prepare(first_cut; bound = (n => 3,))
        @test !occursin("input_check_rows", string(code_expr(both)))
        @test both(b) ≈ prepare(kernel; have = (:X, :n, :b), want = :y)(X, 3, b)
        @test_throws DimensionMismatch prepare(first_cut; bound = (n => 9,))
        # Binding another input leaves the check to the calls.
        other = prepare(first_cut; bound = (only(v for v in first_cut.have if v.name === :b) => b,))
        @test other(3) ≈ both(b)
        @test_throws DimensionMismatch other(9)
    end
end

# The check's size is computed from rows that the residual keeps, and a shared value
# that the prefix does not read.
@kernel _input_check_rowwise(X::Matrix{Float64}, theta::Vector{Float64}, y::Vector{Float64}) = begin
    s = sum(X)
    u = exp.(theta)
    density = plate(u, y) do ui, obs
        s * ui - obs
    end
end
RK.input_check!(_input_check_rowwise, :X, input_check_same, :X, :u)
@kernel _input_check_late(X::Matrix{Float64}, n::Int, b::Vector{Float64}, c::Vector{Float64}) = begin
    s = sum(c)
    y = s * sum(X * b)
end
RK.input_check!(_input_check_late, :X, input_check_rows, :X, :n)

@testset "a partition marks the checks of its own split" begin
    X, y = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [0.5, 1.0, 1.5]
    cell = plate_cell(_input_check_rowwise, :density; index = :i)
    cut = prepare(cell; have = (:X, :theta, :y, :i), want = :density_cell)
    split = RK._partition_shared_parts(cut.plan, (); varying = (:i,), preserve_rows = true)
    function run(theta)
        values = (; X, theta, y, i = 2)
        shared = prepare(split.prefix)((values[v.name] for v in split.prefix.have)...)
        known = Dict(zip((v.id for v in split.frontier), length(split.frontier) == 1 ? (shared,) : shared))
        prepare(split.residual)((get(() -> values[v.name], known, v.id) for v in split.residual.have)...)
    end
    @test run([0.1, 0.2, 0.3]) ≈ sum(X) * exp(0.2) - 1.0
    @test_throws DimensionMismatch run([0.1, 0.2, 0.3, 0.4])
    # The prefix takes only what it reads.
    split = RK._partition_shared_parts(prepare(_input_check_late; want = :y).plan, (); varying = (:b,))
    @test [v.name for v in split.prefix.have] == [:c]
end

# A check may read any value of the kernel. `test_nonallocating.jl` does the same with
# `prepare_nonallocating`.
include(joinpath(@__DIR__, "fixtures", "input_check_anywhere.jl"))
@testset "a check can read any value of the kernel" begin
    InputCheckAnywhere.input_check_everywhere(prepare)
end

# A kernel's own check is of an input. Where the kernel computes the value instead, no
# cut runs the check.
@kernel _input_check_own(X::Matrix{Float64}, n::Int, v::Vector{Float64}) = begin
    M = 2 .* X
    y = sum(M * v)
end
RK.input_check!(_input_check_own, :M, input_check_rows, :M, :n)
@testset "a cut that computes a value does not check it" begin
    X, v = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0]
    @test prepare(_input_check_own; want = :y)(X, 9, v) == 2sum(X * v)
    @test prepare(_input_check_own; want = :y, bound = (; X, n = 9))(v) == 2sum(X * v)
    cut = prepare(_input_check_own; have = (:M, :n, :v), want = :y)
    @test cut(2X, 3, v) == 2sum(X * v)
    @test_throws DimensionMismatch cut(2X, 9, v)
end

# A called kernel checks what each call gives it. A computed array, an argument without
# a declared type and any call in a plate or scan skipped the check without a message.
include(joinpath(@__DIR__, "fixtures", "called_input_checks.jl"))
const Called = CalledInputChecks
@testset "every call of a kernel runs its input checks" begin
    (; X, n, ts) = Called.data
    for (name, (spec, expected)) in pairs(Called.kernels)
        cut = prepare(spec; want = :y)
        @testset "$name" begin
            @test cut(X, n, ts) ≈ expected
            for wrong in (n - 1, n + 6)
                @test_throws DimensionMismatch cut(X, wrong, ts)
            end
            @test_throws DimensionMismatch cut([X; 4.0], n, ts)
        end
    end
    # No cell or step, no call.
    for (spec, _) in Called.in_cells
        @test prepare(spec; want = :y)(X, n + 6, Float64[]) == Float64[]
    end
end

@testset "the check of a call runs, whichever inputs are bound" begin
    all_names = keys(Called.data)
    tried = 0
    for name in (:straight, :cells, :cell_value, :carried), bits in 0:7
        spec, expected = Called.kernels[name]
        ports = Tuple(k for (i, k) in enumerate(all_names) if isodd(bits >> (i - 1)))
        cache = PreparationCache()
        function run(n)
            values = merge(Called.data, (; n))
            live = Tuple(values[k] for k in all_names if !(k in ports))
            prepare!(cache, spec; want = :y, bound = values[ports])(live...)
        end
        @test run(3) ≈ expected
        @test_throws DimensionMismatch run(9)
        @test run(3) ≈ expected
        tried += 1
    end
    @test tried == 32
end

# A binding can store what a statement makes of the checked value, so that no statement of
# the kernel reads the value itself: a least-squares fit in place of the product, and the
# number of equal cells in place of the gathered index. The check runs all the same.
@kernel _input_check_times(X::Matrix{Float64}, n::Int, v::Vector{Float64}) = begin
    r = X * v
end
RK.input_check!(_input_check_times, :X, input_check_rows, :X, :n)
@kernel _input_check_fit(X::Matrix{Float64}, y::Vector{Float64}, v::Vector{Float64}, s::Float64, n::Int) = begin
    T = 2 .* X
    mu = _input_check_times(T, n, v)
    terms = plate(y, mu) do yi, mi
        -abs2((yi - mi) / s) / 2 - log(s)
    end
    total::Float64 = sum(terms)
    return total
end
@kernel _input_check_gather(v::Vector{Float64}, g::Vector{Int}, n::Int) = begin
    r = ReactiveKernels._readonly_gather(v, g)
end
RK.input_check!(_input_check_gather, :g, input_check_length, :g, :n)
@kernel _input_check_counts(g::Vector{Int}, x::Vector{Float64}, v::Vector{Float64}, s::Float64, n::Int) = begin
    h::Vector{Int} = g .+ 0
    a = _input_check_gather(v, h, n)
    terms = plate(a, s, x) do ai, si, xi
        -log1p(exp(ai + si * xi))
    end
    total::Float64 = sum(terms)
    return total
end
@testset "a check runs where a binding stores what reads its value" begin
    N = 60
    X = [sin(i * (j + 0.3)) for i in 1:N, j in 1:2]
    y, g, x = cos.(1.7 .* (1:N)), repeat(1:2, inner = N ÷ 2), repeat([0.1, 0.5, 0.9], N ÷ 3)
    v, s = [0.3, -0.2], 0.7
    fit(k) = any(r -> r.op isa RK._LSRegion, k.plan.recipes)
    counts(k) = any(r -> any(o -> o.name === :terms_multiplicity, r.outputs), k.plan.recipes)
    for (spec, data, stored) in ((_input_check_fit, (; X, y), fit), (_input_check_counts, (; g, x), counts))
        expected = prepare(spec; want = :total)(data..., v, s, N)
        @test_throws DimensionMismatch prepare(spec; want = :total)(data..., v, s, N + 1)
        live = prepare(spec; want = :total, bound = data)
        @test stored(live)
        @test live(v, s, N) ≈ expected
        @test_throws DimensionMismatch live(v, s, N + 1)
        given(n) = prepare(spec; want = :total, bound = (; data..., n))
        @test stored(given(N))
        @test given(N)(v, s) ≈ expected
        @test_throws DimensionMismatch given(N + 1)(v, s)
    end
end

# A scan whose steps call a kernel with a check, assigned to a local of an author's array
# type: the check runs, and the local still gets that type's conversion.
struct _InputCheckHalves <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::_InputCheckHalves) = size(x.data)
Base.getindex(x::_InputCheckHalves, i::Int) = x.data[i]
Base.convert(::Type{_InputCheckHalves}, x::Vector{Float64}) = _InputCheckHalves(x ./ 2)
const _input_check_weighted = Called.weighted
@kernel _input_check_steps_halved(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y::_InputCheckHalves = scan(ts; init = 0.0) do total, t
        next = total + _input_check_weighted(X, n, t)
        (next, next)
    end
end
@kernel _input_check_carried_halved(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
    y::_InputCheckHalves = scan(ts; init = 0.0) do last_value, t
        next = _input_check_weighted(X .+ last_value, n, t)
        (next, next)
    end
end
@testset "a checked scan keeps the conversion of the local it is assigned to" begin
    names = keys(Called.data)
    for (spec, like) in ((_input_check_steps_halved, :steps), (_input_check_carried_halved, :carried)), bits in 0:7
        ports = Tuple(k for (i, k) in enumerate(names) if isodd(bits >> (i - 1)))
        function run(n)
            values = merge(Called.data, (; n))
            prepare(spec; want = :y, bound = values[ports])((values[k] for k in names if !(k in ports))...)
        end
        y = run(3)
        @test y isa _InputCheckHalves && y == Called.kernels[like][2] ./ 2
        @test_throws DimensionMismatch run(9)
    end
end

# What a check costs, counted: the cells share its work where they share its arguments,
# and work that they share stays outside the cells beside a check of each cell.
const input_check_calls, input_check_sums = Ref(0), Ref(0)
input_check_counted(X, n) = (input_check_calls[] += 1; input_check_rows(X, n))
input_check_sum(X) = (input_check_sums[] += 1; sum(X))
@kernel _input_check_counted(X::Matrix{Float64}, n::Int, t::Float64) = begin
    s = input_check_sum(X)
    y = s * t
end
RK.input_check!(_input_check_counted, :X, input_check_counted, :X, :n)
@kernel _input_check_shared_size(X::Matrix{Float64}, n::Int, ts::Vector{Float64}) = begin
    y = plate(ts) do t
        _input_check_counted(X, n, t)
    end
end
@kernel _input_check_cell_size(X::Matrix{Float64}, ns::Vector{Int}, ts::Vector{Float64}) = begin
    y = plate(ns, ts) do n, t
        _input_check_counted(X, n, t)
    end
end
@testset "a check does not repeat the work that cells share" begin
    X, ts = [1.0 2.0; 2.0 -1.0; 3.0 0.5], [2.0, -1.0, 0.5, 4.0]
    for (spec, right, wrong, checks) in ((_input_check_shared_size, 3, 9, 1),
                                         (_input_check_cell_size, fill(3, 4), [3, 3, 9, 3], 4))
        cut = prepare(spec; want = :y)
        input_check_calls[] = input_check_sums[] = 0
        @test cut(X, right, ts) ≈ sum(X) .* ts
        @test (input_check_calls[], input_check_sums[]) == (checks, 1)
        @test_throws DimensionMismatch cut(X, wrong, ts)
    end
end

@testset "kernels derived from a call keep its check" begin
    (; X, n, ts) = Called.data
    for name in (:cells, :cell_size, :cell_value, :straight)
        spec, expected = Called.kernels[name]
        cut = prepare(spec; want = :y)
        lanes = vectorize(cut; batched = :ts)
        @test lanes(X, n, hcat(ts, 2ts)) ≈ hcat(expected, 2expected)
        @test_throws DimensionMismatch lanes(X, n + 6, hcat(ts, 2ts))
        name === :straight && continue
        cell = prepare(plate_cell(spec, :y; index = :i); have = (:X, :n, :ts, :i), want = :y_cell)
        @test cell(X, n, ts, 2) ≈ expected[2]
        @test_throws DimensionMismatch cell(X, n + 6, ts, 2)
    end
    split = RK.data_split(Called.straight; data = (:X,), want = :y)
    @test !isempty(split.prepared)
    run(n) = prepare(split.varying)(X, n, ts, prepare(split.data)(X)...)
    @test run(n) ≈ last(Called.kernels.straight)
    @test_throws DimensionMismatch run(n + 6)
    @kernel total(X::Vector{Float64}, n::Int, ts::Vector{Float64}) = begin
        shared = CalledInputChecks.cells(X, n, ts)
        own = CalledInputChecks.cell_size(X, n, ts)
        y = sum(shared) + sum(own)
    end
    cut = prepare(total; want = :y)
    ad = prepare_ad(cut, AutoEnzyme(; mode = Enzyme.Reverse), X, n, ts; active = :ts)
    value, gradient = ad_value_and_gradient(ad, X, n, ts)
    @test value ≈ 2sum(X) * sum(ts) && gradient ≈ fill(2sum(X), 2)
    @test_throws DimensionMismatch ad_value_and_gradient(ad, X, n + 6, ts)
end

@kernel _input_check_names(x::Vector{Float64}) = begin
    y = 2 .* x
end
@testset "input_check! names values and refuses what it cannot run" begin
    @test_throws "not a value of this kernel" RK.input_check!(_input_check_names,
        :z, input_check_length, :z, 1)
    @test_throws "bound to a global name" RK.input_check!(_input_check_names,
        :x, (x, n) -> nothing, :x, 1)
end

# A call of a kernel with several results has a check of its declared input
# types for each result, and each was proven by the next one: a call of which two
# or more results were read had no check, computed with a value its declaration
# excludes and could write into the caller's array. An author's array type whose
# `copy` hands back its argument shows both.
struct InputCheckWrapped <: AbstractVector{Float64}
    x::Vector{Float64}
end
Base.size(w::InputCheckWrapped) = size(w.x)
Base.getindex(w::InputCheckWrapped, i::Int) = w.x[i]
Base.setindex!(w::InputCheckWrapped, v, i::Int) = (w.x[i] = v)
Base.copy(w::InputCheckWrapped) = w
input_check_same(z) = z
const InputCheckVector = Vector{Float64}

@kernel _input_check_two(bank::InputCheckVector) = begin
    kind = string(typeof(bank))
    b = begin
        a = copy(bank)
        a[1] = 7.0
        sum(a)
    end
end
@kernel _input_check_three(bank::InputCheckVector) = begin
    lo = minimum(bank)
    hi = maximum(bank)
    all = sum(bank)
end
@kernel _input_check_one(bank::InputCheckVector) = begin
    b = begin
        a = copy(bank)
        a[1] = 7.0
        sum(a)
    end
end
@kernel _input_check_number(n::Float64) = begin
    kind = string(typeof(n))
    twice = 2n
end
# `spare` is declared and not read.
@kernel _input_check_spare(x::InputCheckVector, spare::InputCheckVector) = begin
    lo = minimum(x)
    hi = maximum(x)
end
@kernel _input_check_spare_one(x::InputCheckVector, spare::InputCheckVector) = begin
    lo = minimum(x)
end
@kernel _input_check_middle(z) = begin
    s = _input_check_two(z)
    t = s.b
    u = s.kind
end

@kernel _input_check_field(z) = begin; r = _input_check_two(z).b; end
@kernel _input_check_record(z) = begin; r = _input_check_two(z); end
@kernel _input_check_both(z) = begin; (; kind, b) = _input_check_two(z); r = (kind, b); end
@kernel _input_check_numbers(z) = begin; r = _input_check_number(z); end
@kernel _input_check_nested(z) = begin; r = _input_check_middle(z); end
@kernel _input_check_calls(z) = begin; r = _input_check_two(z).b + _input_check_two(z).b; end
@kernel _input_check_triple(z) = begin; (; lo, hi, all) = _input_check_three(z); r = lo + hi + all; end
@kernel _input_check_pair(z) = begin; (; lo, hi, all) = _input_check_three(z); r = lo + all; end
@kernel _input_check_arms(z, on::Bool) = begin
    (; kind, b) = _input_check_two(z)
    r = on ? length(kind) + 0.0 : b
end
@kernel _input_check_unread(x, z) = begin
    s = input_check_same(z)
    (; lo, hi) = _input_check_spare(x, s)
    r = lo + hi
end
# Each result reads one of the two arguments.
@kernel _input_check_halves(a::Float64, b::Float64) = begin
    u = a + 1.0
    v = b + 2.0
end
@kernel _input_check_bound(x, z) = begin; (; u, v) = _input_check_halves(x, z); r = u + v; end
@kernel _input_check_bound_turned(x, z) = begin; (; v, u) = _input_check_halves(x, z); r = v + u; end
@kernel _input_check_bound_fields(x, z) = begin
    r = _input_check_halves(x, z).u + _input_check_halves(x, z).v
end
# What a call computes from a bound argument alone runs at preparation.
input_check_float(::Float64) = 2.0
input_check_float(::Int) = error("the called body ran")
@kernel _input_check_body(a::Float64, b::Float64) = begin
    u = input_check_float(a)
    v = b + 2.0
end
@kernel _input_check_body_turned(a::Float64, b::Float64) = begin
    v = b + 2.0
    u = input_check_float(a)
end
@kernel _input_check_body_one(a::Float64, b::Float64) = begin
    u = input_check_float(a)
    r = u + b
    return r
end
@kernel _input_check_body_array(a::InputCheckVector, b::Float64) = begin
    u = begin
        c = copy(a)
        c[1] = 7.0
        sum(c)
    end
    v = b + 2.0
end
@kernel _input_check_runs(x, z) = begin; (; u, v) = _input_check_body(x, z); r = u + v; end
@kernel _input_check_runs_turned(x, z) = begin; (; u, v) = _input_check_body_turned(x, z); r = u + v; end
@kernel _input_check_runs_one(x, z) = begin; r = _input_check_body_one(x, z); end
@kernel _input_check_runs_array(x, z) = begin; (; u, v) = _input_check_body_array(x, z); r = u + v; end
# Adding the check of `a` must preserve the intermediate values copied at preparation.
@kernel _input_check_scaled(a::InputCheckVector, b::Float64) = begin
    mapped = input_check_same.(a)
    total = sum(mapped)
    return total * b
end
@kernel _input_check_kept(x, z) = begin; r = _input_check_scaled(x, z); end
# Neither result reads `c`.
@kernel _input_check_third(a::Float64, b::Float64, c::Float64) = begin
    u = a + 1.0
    v = b + 2.0
end
@kernel _input_check_third_one(a::Float64, b::Float64, c::Float64) = begin
    r = a + b
end
@kernel _input_check_thirds(x, y, z) = begin; (; u, v) = _input_check_third(x, y, z); r = u + v; end
@kernel _input_check_thirds_one(x, y, z) = begin; r = _input_check_third_one(x, y, z); end
# These had their check.
@kernel _input_check_reads_one(z) = begin; (; kind, b) = _input_check_two(z); r = b; end
@kernel _input_check_single(z) = begin; r = _input_check_one(z); end
@kernel _input_check_declared(z::InputCheckVector) = begin; r = _input_check_two(z).b; end
@kernel _input_check_loop(z, n::Int) = begin; r = sum(_input_check_two(z).b for i in 1:n); end
@kernel _input_check_arm(z, on::Bool) = begin; r = on ? _input_check_two(z).b : 0.0; end
@kernel _input_check_unread_one(x, z) = begin
    s = input_check_same(z)
    r = _input_check_spare_one(x, s)
end

@testset "a call checks its declared inputs whichever results are read" begin
    x = [1.0, 2.0]
    text = string(Vector{Float64})
    rows = [
        # Not checked before: two or more results are read.
        (_input_check_field, z -> (z,), 9.0),
        (_input_check_record, z -> (z,), (; kind = text, b = 9.0)),
        (_input_check_both, z -> (z,), (text, 9.0)),
        (_input_check_nested, z -> (z,), (; t = 9.0, u = text)),
        (_input_check_calls, z -> (z,), 18.0),
        (_input_check_triple, z -> (z,), 6.0),
        (_input_check_pair, z -> (z,), 4.0),
        (_input_check_arms, z -> (z, true), length(text) + 0.0),
        (_input_check_arms, z -> (z, false), 9.0),
        (_input_check_unread, z -> (x, z), 3.0),
        # Checked before too.
        (_input_check_reads_one, z -> (z,), 9.0),
        (_input_check_single, z -> (z,), 9.0),
        (_input_check_declared, z -> (z,), 9.0),
        (_input_check_loop, z -> (z, 2), 18.0),
        (_input_check_arm, z -> (z, true), 9.0),
        (_input_check_unread_one, z -> (x, z), 1.0),
    ]
    for (spec, arguments, expected) in rows
        call = prepare(spec; want = :r)
        given = [1.0, 2.0]
        @test call(arguments(given)...) == expected
        @test given == [1.0, 2.0]
        wrong = InputCheckWrapped([1.0, 2.0])
        refused = try
            call(arguments(wrong)...)
        catch e
            e
        end
        @test refused isa MethodError && refused.f isa RK._AuthoredInputCheck
        @test wrong.x == [1.0, 2.0]
    end
    @test length(rows) == 16 && x == [1.0, 2.0]

    number = prepare(_input_check_numbers; want = :r)
    @test number(1.5) == (; kind = "Float64", twice = 3.0)
    @test_throws MethodError number(InputCheckWrapped([1.0, 2.0]))
    @test_throws MethodError number(1)

    # One check runs for each call, however many results are read.
    checks(spec) = count("_input_check(", string(code_expr(prepare(spec; want = :r))))
    @test checks(_input_check_reads_one) == 1
    @test checks(_input_check_field) == 1
    @test checks(_input_check_record) == 1
    @test checks(_input_check_triple) == 1
    @test checks(_input_check_single) == 1

    # A bound argument divides the plan: one result may be computed when it is
    # bound and the other at the call, which checks both arguments then.
    refuses(f) = try
        f()
        false
    catch e
        e isa MethodError && e.f isa RK._AuthoredInputCheck
    end
    for spec in (_input_check_bound, _input_check_bound_turned, _input_check_bound_fields)
        run_all(x, z) = (() -> prepare(spec; want = :r)(x, z),
            () -> prepare(spec; want = :r, bound = (; x))(z),
            () -> prepare(spec; want = :r, bound = (; z))(x),
            () -> prepare(spec; want = :r, bound = (; x, z))())
        @test map(f -> f(), run_all(1.0, 2.0)) == (6.0, 6.0, 6.0, 6.0)
        @test map(refuses, run_all(1, 2.0)) == (true, true, true, true)
        @test map(refuses, run_all(1.0, 2)) == (true, true, true, true)
    end

    # Preparation refuses the bound argument before the called body reads it.
    for (spec, right, wrong, expected) in ((_input_check_runs, 1.0, 1, 6.0), (_input_check_runs_turned, 1.0, 1, 6.0),
            (_input_check_runs_one, 1.0, 1, 4.0),
            (_input_check_runs_array, [1.0, 2.0], InputCheckWrapped([1.0, 2.0]), 13.0),
            (_input_check_kept, [1.0, 2.0], InputCheckWrapped([1.0, 2.0]), 6.0))
        call = prepare(spec; want = :r, bound = (; x = right))
        @test call(2.0) == expected
        @test refuses(() -> call(2))
        @test refuses(() -> prepare(spec; want = :r, bound = (; x = wrong)))
        right isa Vector && @test right == [1.0, 2.0] && wrong.x == [1.0, 2.0]
    end

    # Three arguments, each bound or live, one of them of another type.
    tried = 0
    for (spec, expected) in ((_input_check_thirds, 6.0), (_input_check_thirds_one, 3.0)), wrong in (nothing, :x, :y, :z), bits in 0:7
        given = map(k -> k === wrong ? 1 : (x = 1.0, y = 2.0, z = 3.0)[k], (x = :x, y = :y, z = :z))
        bound = Tuple(k for (i, k) in enumerate((:x, :y, :z)) if isodd(bits >> (i - 1)))
        live = Tuple(given[k] for k in (:x, :y, :z) if !(k in bound))
        run() = isempty(bound) ? prepare(spec; want = :r)(live...) :
            prepare(spec; want = :r, bound = NamedTuple{bound}(given))(live...)
        @test wrong === nothing ? run() == expected : refuses(run)
        tried += 1
    end
    @test tried == 64

    # Results the caller hands in bypass the call and its check.
    supplied = prepare(_input_check_both; have = (:kind, :b), want = :r)
    @test supplied("given", 1.0) == ("given", 1.0)
    @test !occursin("_input_check(", string(code_expr(supplied)))
end
end
