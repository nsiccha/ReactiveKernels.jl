using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# `plate_cell` makes ONE cell of an authored plate a graph value at a runtime
# index: the plate's own scalar body at that position, with a single-consumer
# plate upstream composed into it (snag `rkppl-per-subjec-a3d6e6d8`, user
# decision `06z2prg`, option 1a).

@kernel _cell_scaled(x, s::Float64) = begin
    pw = plate(x) do xi
        v::Float64 = xi * s + 1.0
        v
    end
    total = sum(pw)
    return total
end

# A location plate feeding a density plate, the shape RKPPL emits for an
# `@plate for` loop with a cell local and an observation. `x` is declared a
# vector: an undeclared `x` might be a scalar, and a plate over scalars returns
# its cell value itself, so `loc` would not be composed into a `dens` cell
# (RK 0.1.442, `_compose_authored_plates`).
@kernel _cell_chain(x::AbstractVector{Float64}, y, s::Float64) = begin
    loc = plate(x) do xi
        exp(xi * s)
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    total = sum(dens)
    return total
end

# The location reads whole values at the cell's own position, as RKPPL's
# `@plate for i in eachindex(y)` cells read `log_k[i]`.
@kernel _cell_indexed(positions, y, log_k, scale::Float64) = begin
    loc = plate(positions) do i
        exp(log_k[i])
    end
    dens = plate(loc, y) do li, yi
        -((yi - li) / scale)^2 / 2 - log(scale)
    end
    total = sum(dens)
    return total
end

# One array of observations per cell (ragged, empty allowed): nested plates.
@kernel _cell_grouped(groups, scale::Float64) = begin
    group_density = plate(groups) do observations
        pointwise = plate(observations) do x
            -0.5 * (x / scale)^2 - log(scale)
        end
        sum(pointwise)
    end
    total = sum(group_density)
    return total
end

# The observation plate reads a selection of another plate's cells, each one
# array: one row of `selected` is that row's whole array.
@kernel _cell_selected_arrays(x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}},
                              index::Vector{Int}, s::Float64) = begin
    loc = plate(x) do xi
        s .* xi
    end
    selected = loc[index]
    dens = plate(selected, y) do m, yi
        pointwise = plate(m, yi) do mk, yk
            -(mk - yk)^2 / 2
        end
        sum(pointwise)
    end
    total = sum(dens)
    return total
end

@kernel _cell_matrix(M, v) = begin
    cells = plate(M, v) do m, vi
        m^2 + vi
    end
    return cells
end

_cell_central(f, x; h = 1e-6) = (f(x + h) - f(x - h)) / (2h)

@testset "plate_cell: one cell at a runtime index" begin
    x = [0.3, -1.2, 2.0, 0.7]
    s = 1.7
    before = length(kernel_graph(_cell_scaled).recipes)
    cellspec = plate_cell(_cell_scaled, :pw; index = :i)
    @test length(kernel_graph(_cell_scaled).recipes) == before
    # The cell's value has the plate body's declared result type.
    @test cellspec[:pw_cell] isa ReactiveKernels.Value{Float64}
    k = prepare(cellspec; have = (:x, :s, :i), want = :pw_cell)
    full = prepare(_cell_scaled; have = (:x, :s), want = :pw)(x, s)
    @test [k(x, s, i) for i in eachindex(x)] == full
    @test prepare(cellspec)(x, s, 2) == full[2]
    @test_throws BoundsError k(x, s, 0)
    @test_throws BoundsError k(x, s, length(x) + 1)
    bound = prepare(cellspec; have = (:x, :s, :i), want = :pw_cell, bound = (; x))
    @test [bound(s, i) for i in eachindex(x)] == full
    ignoring = prepare(cellspec; have = (:x, :s, :i), want = :pw_cell, on_error = :ignore)
    @test [ignoring(x, s, i) for i in eachindex(x)] == full
    @test_throws ArgumentError plate_cell(_cell_scaled, :total)
    @test_throws ArgumentError plate_cell(cellspec, :pw; index = :i, name = :pw_cell)
end

@testset "plate_cell: a single-consumer upstream plate runs at the cell only" begin
    k = prepare(plate_cell(_cell_chain, :dens; index = :i);
        have = (:x, :y, :s, :i), want = :dens_cell)
    full = prepare(_cell_chain; have = (:x, :y, :s), want = :dens)
    function data(n)
        x = collect(range(-1.0, 1.0; length = n))
        (x, 2 .* sin.(x), 0.8)
    end
    x, y, s = data(9)
    reference = full(x, y, s)
    @test [k(x, y, s, i) for i in eachindex(x)] ≈ reference
    # The cell does not materialize the location plate over the domain.
    allocated(x, y, s) = (k(x, y, s, 3); @allocated k(x, y, s, 3))
    small, large = allocated(data(10)...), allocated(data(100_000)...)
    @test large == small
    # A scalar cell needs no intermediate one-element result arrays.
    @test large == 0
end

@testset "plate_cell: captured whole values read at the cell's position" begin
    n = 6
    positions = collect(1:n)
    log_k = collect(range(-0.5, 0.5; length = n))
    y = [1.1, 0.4, 0.9, 1.8, 0.2, 1.4]
    spec = plate_cell(_cell_indexed, :dens; index = :i)
    k = prepare(spec; have = (:positions, :y, :log_k, :scale, :i), want = :dens_cell)
    full = prepare(_cell_indexed; have = (:positions, :y, :log_k, :scale), want = :dens)
    @test [k(positions, y, log_k, 0.7, i) for i in 1:n] ≈ full(positions, y, log_k, 0.7)
    bound = prepare(spec; have = (:positions, :y, :log_k, :scale, :i), want = :dens_cell,
        bound = (; positions, y))
    @test [bound(log_k, 0.7, i) for i in 1:n] ≈ full(positions, y, log_k, 0.7)
    # An active captured vector beside bound constant data, under native Reverse.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 4)
        ad = prepare_ad(bound, backend, log_k, 0.7, i; active = :log_k)
        value, dlog_k = ad_value_and_gradient(ad, log_k, 0.7, i)
        @test value ≈ bound(log_k, 0.7, i)
        @test count(!iszero, dlog_k) == 1
        e = zeros(n); e[i] = 1.0
        @test dlog_k[i] ≈ _cell_central(h -> bound(log_k .+ h .* e, 0.7, i), 0.0) rtol = 1e-6
    end
end

@testset "plate_cell: nested plates over one array per cell" begin
    groups = [[0.2, 0.7], Float64[], [-1.2], [0.1, 0.4, -0.3]]
    k = prepare(plate_cell(_cell_grouped, :group_density; index = :i);
        have = (:groups, :scale, :i), want = :group_density_cell)
    full = prepare(_cell_grouped; have = (:groups, :scale), want = :group_density)
    @test [k(groups, 1.3, i) for i in eachindex(groups)] ≈ full(groups, 1.3)
    @test k(groups, 1.3, 2) == 0.0
    # Reverse through a cell over one array per index leaves the caller's
    # arrays untouched: the slice must not be a fresh container of them.
    original = deepcopy(groups)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 4)
        ad = prepare_ad(k, backend, groups, 1.3, i; active = :scale)
        value, dscale = ad_value_and_gradient(ad, groups, 1.3, i)
        @test value ≈ k(groups, 1.3, i)
        @test dscale ≈ _cell_central(s -> k(groups, s, i), 1.3) rtol = 1e-6
        @test groups == original
    end
    @test [k(groups, 1.3, i) for i in eachindex(groups)] ≈ full(groups, 1.3)
end

# A gather of a vector holding one array per row, read at one row, is that
# row's array. Held bare it was taken for the reading plate's rows: the cell
# stopped with `internal: a plate of one cell by construction has axes
# (Base.OneTo(3),)` (snag `rkppl-0-1-291-ra-833a4df7`).
@testset "plate_cell: a selection of another plate's array cells" begin
    k = prepare(plate_cell(_cell_selected_arrays, :dens; index = :i);
        have = (:x, :y, :index, :s, :i), want = :dens_cell)
    full = prepare(_cell_selected_arrays; have = (:x, :y, :index, :s), want = :dens)
    x = [[0.2, 0.7], Float64[], [-1.2], [0.1, 0.4, -0.3]]
    index = [4, 1, 2]
    y = [[1.0, 0.5, 0.2], [0.3, 0.1], Float64[]]
    reference = full(x, y, index, 1.3)
    @test reference ≈ [sum(-(1.3 .* x[j] .- yi) .^ 2 ./ 2; init = 0.0)
                       for (j, yi) in zip(index, y)]
    @test [k(x, y, index, 1.3, i) for i in eachindex(y)] ≈ reference
    @test k(x, y, index, 1.3, 3) == 0.0
    @test_throws BoundsError k(x, y, index, 1.3, 4)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 2)
        ad = prepare_ad(k, backend, x, y, index, 1.3, i; active = :s)
        value, ds = ad_value_and_gradient(ad, x, y, index, 1.3, i)
        @test value ≈ reference[i]
        @test ds ≈ _cell_central(s -> k(x, y, index, s, i), 1.3) rtol = 1e-6
    end
    # The cell computes its own row of the selected plate only.
    function allocated(n)
        xs = [fill(0.1j, 3) for j in 1:n]
        ys = [fill(0.2, 3) for _ in 1:n]
        order = collect(n:-1:1)
        k(xs, ys, order, 1.3, 2)
        @allocated k(xs, ys, order, 1.3, 2)
    end
    @test allocated(10) == allocated(10_000)
end

# A dotted call over one array per cell, read at one row, takes that row's
# array as one element, as it does over the whole vector. It ran over the
# array's entries instead: `sum.(pred)` stopped with `internal: a plate of one
# cell by construction has axes (Base.OneTo(3),)`, and a plate that reads the
# value at an index got the first entry's (snag `partition-of-sum-ace5f2b9`).
_cell_squared_sum(v) = sum(v)^2
_cell_weighted_sum(v, w) = w * sum(v)
@kernel _cell_reduced_arrays(x::Vector{Float64}, t::Vector{Vector{Float64}},
                             y::Vector{Float64}, g::Vector{Int}, s::Float64) = begin
    pred = plate(x, t) do xi, ti
        (s * xi) .* ti
    end
    ends = plate(x) do xi
        (s * xi, xi - s)
    end
    summed = sum.(pred)
    squared = _cell_squared_sum.(pred) .+ s .* x
    weighted = _cell_weighted_sum.(pred, x)
    given = s .* _cell_squared_sum.(t)
    gathered = _cell_squared_sum.(pred[g])
    ended = last.(ends)
    stacked = vcat(pred, t)
    summed_dens = plate(summed, y) do m, yi
        -(yi - m)^2 / 2
    end
    squared_dens = plate(squared, y) do m, yi
        -(yi - m)^2 / 2
    end
    weighted_dens = plate(weighted, y) do m, yi
        -(yi - m)^2 / 2
    end
    given_dens = plate(given, y) do m, yi
        -(yi - m)^2 / 2
    end
    gathered_dens = plate(gathered, y) do m, yi
        -(yi - m)^2 / 2
    end
    ended_dens = plate(ended, y) do m, yi
        -(yi - m)^2 / 2
    end
    indexed_dens = plate(g, y) do i, yi
        -(yi - squared[i])^2 / 2
    end
    stacked_dens = plate(g, y) do i, yi
        -(yi - sum(stacked[i]))^2 / 2
    end
    total = sum(summed_dens) + sum(squared_dens) + sum(weighted_dens) + sum(given_dens) +
        sum(gathered_dens) + sum(ended_dens) + sum(indexed_dens) + sum(stacked_dens)
    return total
end

@testset "plate_cell: a dotted call over another plate's array cells" begin
    x, y, g = [0.3, -0.2, 0.5, 0.1], [0.2, -0.4, 0.1, 0.6], [3, 1, 4, 2]
    have = (:x, :t, :y, :g, :s)
    cells(t, s) = [(s * xi) .* ti for (xi, ti) in zip(x, t)]
    squared(t, s) = [sum(p)^2 + s * xi for (p, xi) in zip(cells(t, s), x)]
    locations = (
        summed_dens = (t, s) -> [sum(p) for p in cells(t, s)],
        squared_dens = squared,
        weighted_dens = (t, s) -> [xi * sum(p) for (p, xi) in zip(cells(t, s), x)],
        given_dens = (t, s) -> [s * sum(ti)^2 for ti in t],
        gathered_dens = (t, s) -> [sum(p)^2 for p in cells(t, s)][g],
        ended_dens = (t, s) -> x .- s,
        indexed_dens = (t, s) -> squared(t, s)[g],
        stacked_dens = (t, s) -> [sum(p) for p in cells(t, s)][g])
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    @testset "$name" for (name, location) in pairs(locations)
        cell = Symbol(name, :_cell)
        k = prepare(plate_cell(_cell_reduced_arrays, name; index = :i);
            have = (have..., :i), want = cell)
        reference(t, s, i) = -(y[i] - location(t, s)[i])^2 / 2
        # Cells of several entries, of one entry, and of none.
        for t in ([[1.0, 2.0, 0.5], [1.0, 3.0], [0.4, 0.1, 0.2, 0.9], [2.0]],
                  [[1.0], [1.0, 2.0], [1.0], Float64[]])
            @test [k(x, t, y, g, 1.3, i) for i in 1:4] ≈ [reference(t, 1.3, i) for i in 1:4]
        end
        t = [[1.0, 2.0, 0.5], [1.0, 3.0], [0.4, 0.1, 0.2, 0.9], [2.0]]
        ad = prepare_ad(k, backend, x, t, y, g, 1.3, 1; active = :s)
        for i in 1:4
            value, ds = ad_value_and_gradient(ad, x, t, y, g, 1.3, i)
            @test value ≈ reference(t, 1.3, i)
            @test ds ≈ _cell_central(s -> reference(t, s, i), 1.3) rtol = 1e-6
        end
    end
end

# Elements that a dotted call takes as one without help, `missing` and strings,
# keep the gather inside the call at one row, without an array of that row.
@kernel _cell_single_elements(x::Vector{Float64}, a::Vector{Union{Missing,Float64}},
                              names::Vector{String}, y::Vector{Float64}, g::Vector{Int}) = begin
    filled = coalesce.(a[g], x)
    named = ifelse.(names[g] .== "b", x, 2 .* x)
    dens = plate(filled, named, y) do f, n, yi
        f * n - yi
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: a gather of missing values or strings inside a dotted call" begin
    x, y, g = [0.3, -0.2, 0.5, 0.1], [0.2, -0.4, 0.1, 0.6], [3, 1, 4, 2]
    a, names = [0.4, missing, 0.7, -0.3], ["b", "a", "b", "c"]
    have = (:x, :a, :names, :y, :g, :i)
    k = prepare(plate_cell(_cell_single_elements, :dens; index = :i); have, want = :dens_cell)
    @test [k(x, a, names, y, g, i) for i in 1:4] ≈
        coalesce.(a[g], x) .* ifelse.(names[g] .== "b", x, 2 .* x) .- y
    k(x, a, names, y, g, 1)
    @test (@allocated k(x, a, names, y, g, 1)) <= 32
end

@testset "plate_cell: Cartesian and linear positions, extruded arguments" begin
    M = reshape(collect(1.0:12.0), 3, 4)
    v = [10.0 20.0 30.0 40.0]
    k = prepare(plate_cell(_cell_matrix, :cells; index = :i);
        have = (:M, :v, :i), want = :cells_cell)
    full = prepare(_cell_matrix; have = (:M, :v), want = :cells)(M, v)
    @test all(k(M, v, I) == full[I] for I in CartesianIndices(full))
    @test all(k(M, v, j) == full[j] for j in eachindex(full))
end

@testset "plate_cell: several plates at one index port" begin
    first = plate_cell(_cell_chain, :loc; index = :i)
    both = plate_cell(first, :dens; index = :i)
    k = prepare(both; have = (:x, :y, :s, :i), want = (:loc_cell, :dens_cell))
    x, y = [0.1, 0.5, -0.4], [1.0, 2.0, 0.5]
    loc = prepare(_cell_chain; have = (:x, :y, :s), want = :loc)(x, y, 0.9)
    dens = prepare(_cell_chain; have = (:x, :y, :s), want = :dens)(x, y, 0.9)
    @test all(k(x, y, 0.9, i) == (loc[i], dens[i]) for i in 1:3)
end

# A location plate read by two density plates, the shape RKPPL emits for an
# `@plate for` cell whose shared work feeds two observations.
const _CELL_FORK_CALLS = Ref(0)
_cell_fork_exp(v) = (_CELL_FORK_CALLS[] += 1; exp(v))
@kernel _cell_fork(x, y, z, s::Float64) = begin
    loc = plate(x) do xi
        _cell_fork_exp(xi * s)
    end
    dy = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    dz = plate(loc, z) do li, zi
        -(zi - 2li)^2 / 2
    end
    total = sum(dy) + sum(dz)
    return total
end

@testset "plate_cell: a plate read only by cells at one position runs at that cell" begin
    cells = plate_cell(plate_cell(_cell_fork, :dy; index = :i), :dz; index = :i)
    k = prepare(cells; have = (:x, :y, :z, :s, :i), want = (:dy_cell, :dz_cell))
    full = prepare(_cell_fork; have = (:x, :y, :z, :s), want = (:dy, :dz))
    function data(n)
        xs = collect(range(-1.0, 1.0; length = n))
        (xs, 2 .* sin.(xs), cos.(xs), 0.8)
    end
    x, y, z, s = data(9)
    dy, dz = full(x, y, z, s)
    @test all(k(x, y, z, s, i) == (dy[i], dz[i]) for i in eachindex(x))
    # The cells run the location once, at their position: not the whole
    # plate, and not once per cell (snag `partition-over-s-c28c8326`).
    _CELL_FORK_CALLS[] = 0
    k(x, y, z, s, 4)
    @test _CELL_FORK_CALLS[] == 1
    @test length(findall("_cell_fork_exp", string(k.ast))) == 1
    allocated(args...) = (k(args..., 3); @allocated k(args..., 3))
    small, large = allocated(data(10)...), allocated(data(100_000)...)
    @test large == small
    # The whole kernel still evaluates the location once per cell.
    total = prepare(_cell_fork; have = (:x, :y, :z, :s), want = :total)
    _CELL_FORK_CALLS[] = 0
    total(x, y, z, s)
    @test _CELL_FORK_CALLS[] == length(x)
    # Distinct index ports retain independent positions without materializing
    # their shared location plate: it runs at each distinct position read.
    separate = plate_cell(plate_cell(_cell_fork, :dy; index = :i), :dz; index = :j)
    selected = prepare(separate; have = (:x, :y, :z, :s, :i, :j),
        want = (:dy_cell, :dz_cell))
    for (i, j) in ((1, 1), (2, 7), (9, 3))
        _CELL_FORK_CALLS[] = 0
        @test selected(x, y, z, s, i, j) == (dy[i], dz[j])
        @test _CELL_FORK_CALLS[] == (i == j ? 1 : 2)
    end
end

@testset "plate_cell: native Enzyme Reverse through a composed cell" begin
    k = prepare(plate_cell(_cell_chain, :dens; index = :i);
        have = (:x, :y, :s, :i), want = :dens_cell)
    x = collect(range(-1.0, 1.0; length = 7))
    y = 2 .* sin.(x)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 4, 7)
        scalar = prepare_ad(k, backend, x, y, 0.8, i; active = :s)
        value, gradient = ad_value_and_gradient(scalar, x, y, 0.8, i)
        @test value ≈ k(x, y, 0.8, i)
        @test gradient ≈ _cell_central(s -> k(x, y, s, i), 0.8) rtol = 1e-6
        vector = prepare_ad(k, backend, x, y, 0.8, i; active = :x)
        _, dx = ad_value_and_gradient(vector, x, y, 0.8, i)
        @test count(!iszero, dx) == 1
        e = zeros(length(x)); e[i] = 1.0
        @test dx[i] ≈ _cell_central(h -> k(x .+ h .* e, y, 0.8, i), 0.0) rtol = 1e-6
    end
end

# Upstream arrays the cell reads only at its own row (`log_k[i]`, `shift[i]`):
# a dotted predictor over a gather of a matrix product's rows, and gathers on
# their own. Each is computed at the cell's row only (increment 1b).
@kernel _cell_upstream(positions::Vector{Int}, y, w, codes::Vector{Int},
                       Z::Matrix{Float64}, F::Matrix{Float64}, a::Float64) = begin
    R = Z * F'
    eta = R[codes, 1]
    log_k = a .+ 0.5 .* w .+ eta
    shift = R[codes, 2]
    loc = plate(positions) do i
        exp(log_k[i]) + shift[i]
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    total = sum(dens)
    return total
end

function _cell_upstream_data(n; levels = max(1, n ÷ 2))
    (; positions = collect(1:n), y = sin.(1:n),
       w = collect(range(-1.0, 1.0; length = n)),
       codes = [mod1(3j, levels) for j in 1:n],
       Z = reshape(collect(range(-0.5, 0.7; length = 2levels)), levels, 2))
end

const _CELL_F = [0.8 0.0; 0.3 0.5]
const _CELL_HAVE = (:positions, :y, :w, :codes, :Z, :F, :a)

@testset "plate_cell: upstream arrays computed at the cell's row" begin
    spec = plate_cell(_cell_upstream, :dens; index = :i)
    k = prepare(spec; have = (_CELL_HAVE..., :i), want = :dens_cell)
    full = prepare(_cell_upstream; have = _CELL_HAVE, want = :dens)
    d = _cell_upstream_data(9)
    reference = full(d..., _CELL_F, 0.3)
    @test [k(d..., _CELL_F, 0.3, i) for i in d.positions] ≈ reference
    # Neither the predictors nor the product are computed for the domain.
    allocated(d) = (k(d..., _CELL_F, 0.3, 2); @allocated k(d..., _CELL_F, 0.3, 2))
    small, large = allocated(_cell_upstream_data(10)), allocated(_cell_upstream_data(100_000))
    @test large == small
    @test large < 8 * 1000
    bound = prepare(spec; have = (_CELL_HAVE..., :i), want = :dens_cell,
        bound = (; d.positions, d.y, d.w, d.codes))
    @test [bound(d.Z, _CELL_F, 0.3, i) for i in d.positions] ≈ reference
    # An operand extruded by broadcasting, and a value also wanted whole.
    one_w = (; d..., w = [0.2])
    @test [k(one_w..., _CELL_F, 0.3, i) for i in d.positions] ≈ full(one_w..., _CELL_F, 0.3)
    both = prepare(spec; have = (_CELL_HAVE..., :i), want = (:dens_cell, :log_k))
    log_k = prepare(_cell_upstream; have = _CELL_HAVE, want = :log_k)(d..., _CELL_F, 0.3)
    @test all(both(d..., _CELL_F, 0.3, i) == (k(d..., _CELL_F, 0.3, i), log_k)
              for i in d.positions)
    # The cell's own reads are checked, and operand shapes as a whole.
    @test_throws BoundsError k(d..., _CELL_F, 0.3, 10)
    bad_code = (; d..., codes = [d.codes[1], size(d.Z, 1) + 1, d.codes[3:end]...])
    @test_throws BoundsError k(bad_code..., _CELL_F, 0.3, 2)
    @test_throws DimensionMismatch k((; d..., w = [d.w; 0.0])..., _CELL_F, 0.3, 2)
end

@testset "plate_cell: native Enzyme Reverse through upstream rows" begin
    k = prepare(plate_cell(_cell_upstream, :dens; index = :i);
        have = (_CELL_HAVE..., :i), want = :dens_cell)
    d = _cell_upstream_data(9)
    original = deepcopy(d)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 6)
        value = k(d..., _CELL_F, 0.3, i)
        matrix = prepare_ad(k, backend, d..., _CELL_F, 0.3, i; active = :Z)
        v, dZ = ad_value_and_gradient(matrix, d..., _CELL_F, 0.3, i)
        @test v ≈ value
        # Only the row of Z the cell gathers has a derivative.
        @test findall(vec(any(!iszero, dZ; dims = 2))) == [d.codes[i]]
        for column in 1:2
            e = zero(d.Z); e[d.codes[i], column] = 1.0
            @test dZ[d.codes[i], column] ≈ _cell_central(
                h -> k((; d..., Z = d.Z .+ h .* e)..., _CELL_F, 0.3, i), 0.0) rtol = 1e-6
        end
        scalar = prepare_ad(k, backend, d..., _CELL_F, 0.3, i; active = :a)
        _, da = ad_value_and_gradient(scalar, d..., _CELL_F, 0.3, i)
        @test da ≈ _cell_central(a -> k(d..., _CELL_F, a, i), 0.3) rtol = 1e-6
        factor = prepare_ad(k, backend, d..., _CELL_F, 0.3, i; active = :F)
        _, dF = ad_value_and_gradient(factor, d..., _CELL_F, 0.3, i)
        e = zero(_CELL_F); e[2, 1] = 1.0
        @test dF[2, 1] ≈ _cell_central(h -> k(d..., _CELL_F .+ h .* e, 0.3, i), 0.0) rtol = 1e-6
    end
    @test d == original
end

# A population predictor `X * beta` read as an operand of the dotted
# predictor: a matrix-vector product, computed at the cell's row as well.
@kernel _cell_population(positions::Vector{Int}, y, X::Matrix{Float64},
                         beta::Vector{Float64}, codes::Vector{Int}, Z) = begin
    pop = X * beta
    log_k = pop .+ Z[codes, 1]
    loc = plate(positions) do i
        exp(log_k[i])
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: a matrix-vector product read by a dotted predictor" begin
    have = (:positions, :y, :X, :beta, :codes, :Z)
    k = prepare(plate_cell(_cell_population, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_population; have, want = :dens)
    function data(n)
        x = collect(range(-1.0, 1.0; length = n))
        (; positions = collect(1:n), y = cos.(1:n), X = hcat(ones(n), x, x .^ 2),
           beta = [0.1, -0.4, 0.3], codes = [mod1(j, 3) for j in 1:n],
           Z = [0.2 -0.1; 0.5 0.3; -0.3 0.0])
    end
    d = data(7)
    @test [k(d..., i) for i in d.positions] ≈ full(d...)
    allocated(d) = (k(d..., 2); @allocated k(d..., 2))
    @test allocated(data(10)) == allocated(data(100_000))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (2, 5)
        ad = prepare_ad(k, backend, d..., i; active = :beta)
        value, dbeta = ad_value_and_gradient(ad, d..., i)
        @test value ≈ k(d..., i)
        for j in 1:3
            e = zeros(3); e[j] = 1.0
            @test dbeta[j] ≈ _cell_central(h -> k((; d..., beta = d.beta .+ h .* e)..., i),
                0.0) rtol = 1e-6
        end
        design = prepare_ad(k, backend, d..., i; active = :X)
        _, dX = ad_value_and_gradient(design, d..., i)
        @test findall(vec(any(!iszero, dX; dims = 2))) == [i]
    end
    @test d == data(7)
end

# A composed reader can zip the predictor itself as a plate argument, instead
# of reading it through `log_k[i]` inside the cell. Its producer still needs
# only the selected row.
@kernel _cell_batched_population(y, X::Matrix{Float64}, beta::Vector{Float64},
                                 codes::Vector{Int}, Z) = begin
    pop = X * beta
    log_k = pop .+ Z[codes, 1]
    dens = plate(log_k, y) do li, yi
        -(yi - exp(li))^2 / 2
    end
    return sum(dens)
end

@testset "plate_cell: batched predictor inputs run at the selected row" begin
    have = (:y, :X, :beta, :codes, :Z)
    k = prepare(plate_cell(_cell_batched_population, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_batched_population; have, want = :dens)
    function data(n)
        x = collect(range(-1.0, 1.0; length = max(n, 2)))[1:n]
        (; y = cos.(1:n), X = hcat(ones(n), x), beta = [0.1, -0.4],
           codes = [mod1(j, 3) for j in 1:n], Z = [0.2 -0.1; 0.5 0.3; -0.3 0.0])
    end
    d = data(7)
    @test [k(d..., i) for i in eachindex(d.y)] ≈ full(d...)
    singleton = (; data(1)..., y = d.y)
    @test [k(singleton..., i) for i in eachindex(singleton.y)] ≈ full(singleton...)
    allocated(d) = (k(d..., 2); @allocated k(d..., 2))
    @test allocated(data(10)) == allocated(data(100_000))
    @test_throws BoundsError k(d..., length(d.y) + 1)
    @test_throws DimensionMismatch k((; d..., y = [d.y; 0.0])..., 2)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(k, backend, d..., 2; active = :Z)
    value, dZ = ad_value_and_gradient(ad, d..., 2)
    @test value ≈ k(d..., 2)
    @test findall(vec(any(!iszero, dZ; dims = 2))) == [d.codes[2]]
end

# A plate's output read whole by a later plate at that plate's own position
# (`pred[i]`), the shape RKPPL emits for a caller-owned law observing a kernel
# plate's per-row output (snag `brm-s-nlme-subje-f6f0efd3`). The producing
# plate, and the predictor it reads at its own row, run at the cell's row only.
@kernel _cell_plate_upstream(positions::Vector{Int}, y, rows::Vector{Int}, w,
                             codes::Vector{Int}, z, a::Float64) = begin
    log_k = a .+ 0.5 .* w .+ z[codes]
    pred = plate(rows) do r
        k = exp(log_k[r])
        (k, 2k)
    end
    second = plate(rows, pred) do r, p
        p[2]
    end
    dens = plate(positions, y) do i, yi
        -(yi - second[i])^2 / 2
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: a plate's output read at the cell's own position" begin
    have = (:positions, :y, :rows, :w, :codes, :z, :a)
    k = prepare(plate_cell(_cell_plate_upstream, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_plate_upstream; have, want = :dens)
    function data(n; levels = max(1, n ÷ 2))
        (; positions = collect(1:n), y = sin.(1:n), rows = collect(1:n),
           w = collect(range(-1.0, 1.0; length = n)),
           codes = [mod1(3j, levels) for j in 1:n],
           z = collect(range(-0.5, 0.7; length = levels)))
    end
    d = data(9)
    reference = full(d..., 0.3)
    @test [k(d..., 0.3, i) for i in d.positions] ≈ reference
    # Neither plate nor the predictor is computed for the domain.
    allocated(d) = (k(d..., 0.3, 2); @allocated k(d..., 0.3, 2))
    small, large = allocated(data(10)), allocated(data(100_000))
    @test large == small
    @test large < 8 * 1000
    bound = prepare(plate_cell(_cell_plate_upstream, :dens; index = :i);
        have = (have..., :i), want = :dens_cell,
        bound = (; d.positions, d.y, d.rows, d.w, d.codes))
    @test [bound(d.z, 0.3, i) for i in d.positions] ≈ reference
    # A value also wanted whole is computed whole and read in place.
    both = prepare(plate_cell(_cell_plate_upstream, :dens; index = :i);
        have = (have..., :i), want = (:dens_cell, :second))
    second = prepare(_cell_plate_upstream; have, want = :second)(d..., 0.3)
    @test all(both(d..., 0.3, i) == (k(d..., 0.3, i), second) for i in d.positions)
    # The read keeps its index semantics: a shorter producer is out of bounds
    # at the cells it lacks, as in the whole program, never extruded.
    short = (; d..., rows = [1, 2, 3])
    @test [k(short..., 0.3, i) for i in 1:3] ≈ [k(d..., 0.3, i) for i in 1:3]
    @test_throws BoundsError full(short..., 0.3)
    @test_throws BoundsError k(short..., 0.3, 4)
    @test_throws BoundsError k(d..., 0.3, 10)
    bad_code = (; d..., codes = [d.codes[1], length(d.z) + 1, d.codes[3:end]...])
    @test_throws BoundsError k(bad_code..., 0.3, 2)
    @test_throws DimensionMismatch k((; d..., w = [d.w; 0.0])..., 0.3, 2)
    # Native Enzyme Reverse: only the gathered entry of z has a derivative.
    original = deepcopy(d)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 6)
        latent = prepare_ad(k, backend, d..., 0.3, i; active = :z)
        value, dz = ad_value_and_gradient(latent, d..., 0.3, i)
        @test value ≈ reference[i]
        @test findall(!iszero, dz) == [d.codes[i]]
        e = zero(d.z); e[d.codes[i]] = 1.0
        @test dz[d.codes[i]] ≈ _cell_central(
            h -> k((; d..., z = d.z .+ h .* e)..., 0.3, i), 0.0) rtol = 1e-6
        scalar = prepare_ad(k, backend, d..., 0.3, i; active = :a)
        _, da = ad_value_and_gradient(scalar, d..., 0.3, i)
        @test da ≈ _cell_central(a -> k(d..., a, i), 0.3) rtol = 1e-6
    end
    @test d == original
end

@kernel _cell_batched_matrix(x::Matrix{Float64}, y::Matrix{Float64}, a::Float64) = begin
    loc = x .+ a
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    return dens
end

@testset "plate_cell: a batched matrix keeps its trailing cell coordinate" begin
    k = prepare(plate_cell(_cell_batched_matrix, :dens; index = :i);
        have = (:x, :y, :a, :i), want = :dens_cell)
    full = prepare(_cell_batched_matrix; have = (:x, :y, :a), want = :dens)
    x = reshape(collect(range(-0.5, 0.5; length = 12)), 4, 3)
    y = cos.(x)
    @test [k(x, y, 0.2, I) for I in CartesianIndices(x)] ≈ full(x, y, 0.2)
    @test k(x, y, 0.2, CartesianIndex(2, 3)) ≈ full(x, y, 0.2)[2, 3]
    @test_throws BoundsError k(x, y, 0.2, CartesianIndex(5, 1))
end

const _CELL_GUARD_CALLS = Ref(0)
_cell_guard_value(x, scale) = (_CELL_GUARD_CALLS[] += 1; x * scale)

# `x` is declared a vector so that `loc` is composed into the queried cell
# (see `_cell_chain`).
@kernel _cell_guarded_chain(x::AbstractVector{Float64}, present, y, scale::Float64) = begin
    loc = plate(x, present) do xi, keep
        keep ? _cell_guard_value(xi, scale) : 0.0
    end
    density = plate(loc, y, present) do li, yi, keep
        keep ? -(yi - li)^2 / 2 : 0.0
    end
    return sum(density)
end

@testset "plate_cell: a bound presence guard stays inside the queried cell" begin
    x = collect(range(0.2, 1.0; length = 9))
    y = x .+ 0.1
    present = trues(length(x))
    present[3] = false
    spec = plate_cell(_cell_guarded_chain, :density; index = :i)
    p = plan(spec; have = (:x, :present, :y, :scale, :i), want = :density_cell)
    k = prepare(p; bound = (p.have[1] => x, p.have[2] => present, p.have[3] => y))
    for i in (1, 3, 5, 9)
        _CELL_GUARD_CALLS[] = 0
        @test k(0.7, i) ≈ (present[i] ? -(y[i] - 0.7x[i])^2 / 2 : 0.0)
        @test _CELL_GUARD_CALLS[] == (present[i] ? 1 : 0)
    end
end

# A plate over bound data alone is computed once per binding for a cell too, as
# for the whole kernel, and not again at every evaluation (snag
# `plate-cell-repea-40b612d5`).
const _CELL_DATA_CALLS = Ref(0)
_cell_data_double(x) = (_CELL_DATA_CALLS[] += 1; 2x)
_cell_data_root(x) = (_CELL_DATA_CALLS[] += 1; sqrt(x))
_cell_data_calls(f) = (_CELL_DATA_CALLS[] = 0; f(); _CELL_DATA_CALLS[])

@kernel _cell_data_chain(a::Float64, x::Vector{Float64}) = begin
    c = plate(x) do xi
        _cell_data_double(xi)
    end
    d = plate(c, x) do ci, xi
        ci + xi
    end
    y = plate(d) do di
        a + di
    end
    z = plate(d) do di
        a * di
    end
    total::Float64 = sum(y) + sum(z)
end

@kernel _cell_data_labelled(a::Float64, x::Vector{Float64}, g::Vector{Int}) = begin
    d = plate(x) do xi
        _cell_data_double(xi)
    end
    y = plate(d) do di
        a + di
    end
    total::Float64 = sum(y)
end

# `d` cannot be computed at a row that `keep` leaves out.
@kernel _cell_data_guarded(a::Float64, x::Vector{Float64}, keep::Vector{Bool}) = begin
    c = plate(x) do xi
        _cell_data_root(xi)
    end
    d = plate(c) do ci
        ci + 1.0
    end
    y = plate(d, keep) do di, k
        k ? a + di : 0.0
    end
    total::Float64 = sum(y)
end

@testset "plate_cell: a plate over bound data alone runs once, at preparation" begin
    x = [1.0, 2.0, 3.0]
    have = (:a, :x, :i)
    spec = plate_cell(_cell_data_chain, :y; index = :i)
    k = prepare(spec; have, want = :y_cell, bound = (; x))
    @test [k(0.5, i) for i in 1:3] == 0.5 .+ 3 .* x
    @test _cell_data_calls(() -> foreach(i -> k(0.5, i), 1:3)) == 0
    @test_throws BoundsError k(0.5, 4)
    # Without bound data the cell still runs its producers at its row only.
    free = prepare(spec; have, want = :y_cell)
    @test free(0.5, x, 2) == 6.5
    @test _cell_data_calls(() -> free(0.5, x, 2)) == 1

    # Several cells reading one such plate, and a partition of its rows.
    both = prepare(plate_cell(spec, :z; index = :i); have, want = (:y_cell, :z_cell),
        bound = (; x))
    @test collect(both(0.5, 2)) == [6.5, 3.0]
    @test _cell_data_calls(() -> both(0.5, 2)) == 0
    part = prepare(plate_partition(_cell_data_labelled, :y; by = :g, index = :j);
        have = (:a, :x, :g, :j), want = :partition_total, bound = (; x, g = [1, 1, 2]))
    @test part(0.5, 1) == 7.0
    @test _cell_data_calls(() -> part(0.5, 1)) == 0

    # Each binding of a cached preparation computes its own column.
    cache = PreparationCache()
    for data in (x, 10 .* x, collect(1.0:7.0))
        cached = prepare!(cache, spec; have, want = :y_cell, bound = (; x = data))
        @test cached(0.5, 2) == 0.5 + 3data[2]
        @test _cell_data_calls(() -> cached(0.5, 2)) == 0
    end
end

# Data-only work in the cell's own body: a statement, part of an expression,
# and beside a live vector the cell reads at its own row.
@kernel _cell_data_body(a::Float64, w::Vector{Float64}, x::Vector{Float64}) = begin
    named = plate(x) do xi
        d = _cell_data_double(xi)
        a + d
    end
    part = plate(x) do xi
        a + _cell_data_double(xi)
    end
    scaled = w .* 2.0
    row = plate(eachindex(x), x) do i, xi
        d = _cell_data_double(xi)
        scaled[i] + d
    end
    joined = plate(eachindex(x), x) do i, xi
        scaled[i] + _cell_data_double(xi)
    end
    fixed = plate(x) do xi
        _cell_data_double(xi)
    end
    total::Float64 = sum(named) + sum(part) + sum(row) + sum(joined) + sum(fixed)
end

@testset "plate_cell: data-only work in the cell's body runs once, at preparation" begin
    x, w = [1.0, 2.0, 3.0], [0.1, 0.2, 0.3]
    # `locality = :error` refuses a cell that would compute the live `scaled` whole.
    for (name, calls) in ((:named, 0), (:part, 0), (:row, 0), (:joined, 1), (:fixed, 0))
        spec = plate_cell(_cell_data_body, name; index = :i, name = :cell, locality = :error)
        whole = prepare(_cell_data_body; have = (:a, :w, :x), want = name, bound = (; x))
        k = prepare(spec; have = (:a, :w, :x, :i), want = :cell, bound = (; x))
        @test [k(0.5, w, i) for i in 1:3] == whole(0.5, w)
        @test _cell_data_calls(() -> k(0.5, w, 2)) == calls
    end
end

@testset "plate_cell: an error at another row stays out of the preparation" begin
    spec = plate_cell(_cell_data_guarded, :y; index = :i)
    have = (:a, :x, :keep, :i)
    keep = [true, true, false]
    good, bad = [1.0, 4.0, 9.0], [1.0, 4.0, -1.0]
    k = prepare(spec; have, want = :y_cell, bound = (; x = bad, keep))
    @test k(0.5, 2) == 3.5
    @test_throws DomainError k(0.5, 3)
    # One cache: a binding that throws changes nothing for the others.
    cache = PreparationCache()
    for (x, calls) in ((good, 0), (bad, 1), (4 .* good, 0), (bad, 1))
        cached = prepare!(cache, spec; have, want = :y_cell, bound = (; x, keep))
        @test cached(0.5, 2) == 1.5 + sqrt(x[2])
        @test _cell_data_calls(() -> cached(0.5, 2)) == calls
    end
end

@testset "plate_cell: the gradient beside a plate over bound data alone" begin
    x = [1.0, 2.0, 3.0]
    spec = plate_cell(_cell_data_chain, :z; index = :i)
    k = prepare(spec; have = (:a, :x, :i), want = :z_cell, bound = (; x))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(k, backend, 0.5, 2; active = :a)
    @test _cell_data_calls() do
        @test ad_value_and_gradient(ad, 0.5, 2) == (3.0, 6.0)
    end == 0
end

# A cell reading a row-wise value at several rows: `log_w[r]`, `r` one integer
# vector per cell, as a total over a group of rows reads them (snag
# `compact-cell-sam-d85d96ae`). The predictor and the product rows it gathers
# run at those rows only.
@kernel _cell_ragged(rows::Vector{Vector{Int}}, totals, w, codes::Vector{Int},
                     Z::Matrix{Float64}, F::Matrix{Float64}, a::Float64) = begin
    R = Z * F'
    log_w = a .+ 0.5 .* w .+ R[codes, 1]
    dens = plate(rows, totals) do r, t
        -(t - sum(exp.(log_w[r])))^2 / 2
    end
    total = sum(dens)
    return total
end

# The same rows read through a shared index array, `log_w[rows[k]]`, the
# shape RKPPL and BRM emit for `rows = groups(g => cells)`.
@kernel _cell_ragged_shared(positions::Vector{Int}, rows::Vector{Vector{Int}}, totals,
                            w, codes::Vector{Int}, z, a::Float64) = begin
    log_w = a .+ 0.5 .* w .+ z[codes]
    dens = plate(positions, totals) do k, t
        -(t - sum(exp.(log_w[rows[k]])))^2 / 2
    end
    return dens
end

function _cell_ragged_data(n; size = 3, levels = max(1, n ÷ 4))
    rows = [collect(j:min(j + size - 1, n)) for j in 1:size:n]
    (; rows, totals = collect(range(1.0, 4.0; length = length(rows))),
       w = collect(range(-1.0, 1.0; length = n)),
       codes = [mod1(3j, levels) for j in 1:n],
       Z = reshape(collect(range(-0.5, 0.7; length = 2levels)), levels, 2))
end

const _RAGGED_HAVE = (:rows, :totals, :w, :codes, :Z, :F, :a)

@testset "plate_cell: a value read at several rows of a cell" begin
    spec = plate_cell(_cell_ragged, :dens; index = :i)
    k = prepare(spec; have = (_RAGGED_HAVE..., :i), want = :dens_cell)
    full = prepare(_cell_ragged; have = _RAGGED_HAVE, want = :dens)
    d = _cell_ragged_data(13)
    # A short group, an empty one, a repeated row and unsorted rows.
    d = (; d..., rows = [d.rows..., Int[], [2, 2, 9], [7, 1]],
           totals = [d.totals..., 0.5, 1.5, 2.5])
    reference = full(d..., _CELL_F, 0.3)
    @test [k(d..., _CELL_F, 0.3, i) for i in eachindex(d.rows)] ≈ reference
    # Neither the predictor nor the product is computed for the domain.
    allocated(d) = (k(d..., _CELL_F, 0.3, 2); @allocated k(d..., _CELL_F, 0.3, 2))
    @test allocated(_cell_ragged_data(12)) == allocated(_cell_ragged_data(120_000))
    bound = prepare(spec; have = (_RAGGED_HAVE..., :i), want = :dens_cell,
        bound = (; d.rows, d.totals, d.w, d.codes))
    @test [bound(d.Z, _CELL_F, 0.3, i) for i in eachindex(d.rows)] ≈ reference
    # An operand extruded by broadcasting repeats its row.
    one_w = (; d..., w = [0.2])
    @test [k(one_w..., _CELL_F, 0.3, i) for i in eachindex(d.rows)] ≈
        full(one_w..., _CELL_F, 0.3)
    # The cell's reads are checked, and operand shapes as a whole.
    beyond = (; d..., rows = [d.rows[1], [1, length(d.w) + 1]], totals = d.totals[1:2])
    @test_throws BoundsError full(beyond..., _CELL_F, 0.3)
    @test_throws BoundsError k(beyond..., _CELL_F, 0.3, 2)
    @test_throws DimensionMismatch k((; d..., w = [d.w; 0.0])..., _CELL_F, 0.3, 2)
    # Native Enzyme Reverse: only the gathered rows of Z have a derivative, and
    # a repeated row adds both reads.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    original = deepcopy(d)
    for i in (1, length(d.rows) - 1)
        matrix = prepare_ad(k, backend, d..., _CELL_F, 0.3, i; active = :Z)
        value, dZ = ad_value_and_gradient(matrix, d..., _CELL_F, 0.3, i)
        @test value ≈ reference[i]
        gathered = sort!(unique(d.codes[d.rows[i]]))
        @test findall(vec(any(!iszero, dZ; dims = 2))) == gathered
        for j in gathered
            e = zero(d.Z); e[j, 1] = 1.0
            @test dZ[j, 1] ≈ _cell_central(
                h -> k((; d..., Z = d.Z .+ h .* e)..., _CELL_F, 0.3, i), 0.0) rtol = 1e-6
        end
        scalar = prepare_ad(k, backend, d..., _CELL_F, 0.3, i; active = :a)
        _, da = ad_value_and_gradient(scalar, d..., _CELL_F, 0.3, i)
        @test da ≈ _cell_central(a -> k(d..., _CELL_F, a, i), 0.3) rtol = 1e-6
    end
    @test d == original
end

@testset "plate_cell: several rows read through a shared index array" begin
    have = (:positions, :rows, :totals, :w, :codes, :z, :a)
    k = prepare(plate_cell(_cell_ragged_shared, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_ragged_shared; have, want = :dens)
    function data(n; levels = max(1, n ÷ 4))
        base = _cell_ragged_data(n; levels)
        (; positions = collect(eachindex(base.rows)), base.rows, base.totals, base.w,
           base.codes, z = collect(range(-0.5, 0.7; length = levels)))
    end
    d = data(13)
    reference = full(d..., 0.3)
    @test [k(d..., 0.3, i) for i in d.positions] ≈ reference
    allocated(d) = (k(d..., 0.3, 2); @allocated k(d..., 0.3, 2))
    @test allocated(data(12)) == allocated(data(120_000))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 3)
        ad = prepare_ad(k, backend, d..., 0.3, i; active = :z)
        value, dz = ad_value_and_gradient(ad, d..., 0.3, i)
        @test value ≈ reference[i]
        @test findall(!iszero, dz) == sort!(unique(d.codes[d.rows[i]]))
        j = first(d.codes[d.rows[i]])
        e = zero(d.z); e[j] = 1.0
        @test dz[j] ≈ _cell_central(h -> k((; d..., z = d.z .+ h .* e)..., 0.3, i), 0.0) rtol = 1e-6
    end
end

# Design matrices and group blocks as BRM and RKPPL emit them: an `hcat` design
# with a computed column read by a product, a level block scaled by a
# literal-position read (`z .* tau[1]`), a per-row plate written as one matrix
# column (`hcat`) and read back as `B[:, 1]`, and the same reads inline in a
# dotted predictor. Each runs at the cell's row only.
@kernel _cell_designs(positions::Vector{Int}, y, one, x, year, g::Vector{Int},
                      s::Vector{Int}, beta::Vector{Float64}, z::Matrix{Float64},
                      tau::Vector{Float64}, c0::Float64) = begin
    c = x .- c0
    X = hcat(one, c, year)
    pop = X * beta
    b = z .* tau[1]
    strat = plate(g, s) do gi, si
        z[gi, 1] * tau[si]
    end
    B = hcat(strat)
    col = B[:, 1]
    eta = pop .+ b[g, 1] .+ col
    eta2 = X * beta .+ B[:, 1]
    loc = plate(positions) do i
        exp(eta[i]) + eta2[i]
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    return dens
end

@testset "plate_cell: designs, column reads and level blocks read at the cell's row" begin
    have = (:positions, :y, :one, :x, :year, :g, :s, :beta, :z, :tau, :c0)
    spec = plate_cell(_cell_designs, :dens; index = :i)
    k = prepare(spec; have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_designs; have, want = :dens)
    function data(n; levels = max(2, n ÷ 3))
        (; positions = collect(1:n), y = cos.(1:n), one = ones(n),
           x = collect(range(0.5, 1.5; length = n)), year = collect(range(-1.0, 1.0; length = n)),
           g = [mod1(2j, levels) for j in 1:n], s = [1 + j % 2 for j in 1:n])
    end
    params(levels) = (; beta = [0.1, -0.3, 0.2],
        z = reshape(collect(range(-0.4, 0.6; length = levels)), levels, 1),
        tau = [0.7, 1.3], c0 = 0.9)
    d, p = data(9), params(3)
    reference = full(d..., p...)
    @test [k(d..., p..., i) for i in d.positions] ≈ reference
    pushed = let lp = ReactiveKernels._lowering_plan(k.plan),
                 cells = ReactiveKernels._cell_pushdowns(lp)
        Set(String(cells.producer[c].outputs[1].name) for c in cells.pushed)
    end
    @test issubset(Set(["c", "X", "pop", "b", "strat", "B", "col", "eta", "eta2"]), pushed)
    allocated(d, p) = (k(d..., p..., 2); @allocated k(d..., p..., 2))
    @test allocated(data(12), params(4)) == allocated(data(120_000), params(40_000))
    # `hcat` operands of different heights fail as the whole program does.
    short = (; d..., year = d.year[1:end-1])
    @test_throws DimensionMismatch full(short..., p...)
    @test_throws DimensionMismatch k(short..., p..., 2)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 6), name in (:beta, :z, :tau)
        ad = prepare_ad(k, backend, d..., p..., i; active = name)
        value, dp = ad_value_and_gradient(ad, d..., p..., i)
        @test value ≈ reference[i]
        for j in eachindex(getfield(p, name))
            e = zero(getfield(p, name)); e[j] = 1.0
            @test dp[j] ≈ _cell_central(h -> k(d..., merge(p, NamedTuple{(name,)}(
                (getfield(p, name) .+ h .* e,)))..., i), 0.0) atol = 1e-6
        end
    end
    _, dc = ad_value_and_gradient(prepare_ad(k, backend, d..., p..., 3; active = :c0),
        d..., p..., 3)
    @test dc ≈ _cell_central(c -> k(d..., merge(p, (; c0 = c))..., 3), p.c0) rtol = 1e-6
end

# A joint product's columns read through views, as RKPPL reads a
# per-observation value's columns (`view(P, :, j)`, `_observation_slice_views`;
# snag `column-read-lowe-24508269`): the view is the column read `P[:, j]`,
# alone in RKPPL's `Base.Colon()` spelling and as a dotted operand, so the cell
# computes the product and its `hcat` design at its row only. Read by two
# views, `P` is computed at the union of their rows, so its `hcat` design's
# data operands are row views beside a computed column, which native Enzyme
# Reverse rejects in Base's `_typed_hcat`, as for any `hcat` read at several
# rows (Enzyme snag `native-reverse-t-6d51cae6`; user principle
# `enzyme-fixed-in-enzyme-everywhere`): that gradient is pinned broken.
@kernel _cell_column_view(positions::Vector{Int}, y, one, x, W::Matrix{Float64},
                          c0::Float64) = begin
    c = x .- c0
    X = hcat(one, c)
    P = X * W
    p2 = Base.view(P, Base.Colon(), 2)
    eta = p2 .+ 0.5
    loc = plate(positions) do i
        exp(eta[i])
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    return dens
end

@kernel _cell_column_view_inline(positions::Vector{Int}, y, one, x, W::Matrix{Float64},
                                 c0::Float64) = begin
    c = x .- c0
    X = hcat(one, c)
    P = X * W
    eta = 0.5 .+ 2.0 .* view(P, :, 2)
    loc = plate(positions) do i
        exp(eta[i])
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    return dens
end

@kernel _cell_column_views_two(positions::Vector{Int}, y, one, x, W::Matrix{Float64},
                               c0::Float64) = begin
    c = x .- c0
    X = hcat(one, c)
    P = X * W
    p1 = Base.view(P, Base.Colon(), 1)
    eta = p1 .+ 2.0 .* view(P, :, 2)
    loc = plate(positions) do i
        exp(eta[i])
    end
    dens = plate(loc, y) do li, yi
        -(yi - li)^2 / 2
    end
    return dens
end

@testset "plate_cell: column views of a product read at the cell's row" begin
    have = (:positions, :y, :one, :x, :W, :c0)
    data(n) = (; positions = collect(1:n), y = cos.(1:n), one = ones(n),
        x = collect(range(0.5, 1.5; length = n)))
    W, c0 = [0.1 -0.2; -0.3 0.4], 0.9
    d = data(9)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    @testset "$label" for (label, spec, names, broken) in (
            ("one view", _cell_column_view, ["c", "X", "P", "p2", "eta"], false),
            ("an inline view", _cell_column_view_inline, ["c", "X", "P", "eta"], false),
            ("two views", _cell_column_views_two, ["c", "X", "P", "p1", "eta"], true))
        k = prepare(plate_cell(spec, :dens; index = :i); have = (have..., :i),
            want = :dens_cell)
        reference = prepare(spec; have, want = :dens)(d..., W, c0)
        @test [k(d..., W, c0, i) for i in d.positions] ≈ reference
        pushed = let lp = ReactiveKernels._lowering_plan(k.plan),
                     cells = ReactiveKernels._cell_pushdowns(lp)
            cells === nothing ? Set{String}() :
                Set(String(cells.producer[c].outputs[1].name) for c in cells.pushed)
        end
        @test issubset(Set(names), pushed)
        allocated(d) = (k(d..., W, c0, 2); @allocated k(d..., W, c0, 2))
        @test allocated(data(12)) == allocated(data(120_000))
        for i in (1, 6)
            result = try
                ad_value_and_gradient(prepare_ad(k, backend, d..., W, c0, i; active = :W),
                    d..., W, c0, i)
            catch err
                broken || rethrow()
                err
            end
            if result isa Exception
                @test_broken !(result isa Exception)
                @test nameof(typeof(result)) === :IllegalTypeAnalysisException
                continue
            end
            # Registered Enzyme can fail above; a repaired backend must pass
            # the value and finite-difference checks below.
            value, dW = result
            @test value ≈ reference[i]
            for j in eachindex(W)
                e = zero(W); e[j] = 1.0
                @test dW[j] ≈ _cell_central(h -> k(d..., W .+ h .* e, c0, i), 0.0) rtol = 1e-6
            end
            broken && continue
            _, dc = ad_value_and_gradient(
                prepare_ad(k, backend, d..., W, c0, i; active = :c0), d..., W, c0, i)
            @test dc ≈ _cell_central(c -> k(d..., W, c, i), c0) rtol = 1e-6
        end
    end
end

# An `hcat` design read at several rows of a cell: values run at those rows.
# Native Enzyme Reverse rejects Base `hcat` of views beside dense arrays
# (`IllegalTypeAnalysisException` in `_typed_hcat`), which those rows are. That
# is an Enzyme gap, fixed in Enzyme rather than worked around in RK (Enzyme
# snag `native-reverse-t-6d51cae6`; user principle
# `enzyme-fixed-in-enzyme-everywhere`), so the gradient is pinned broken: an
# "Unexpected Pass" signals the repair.
@kernel _cell_ragged_design(positions::Vector{Int}, rows::Vector{Vector{Int}}, totals,
                            one, x, beta::Vector{Float64}, c0::Float64) = begin
    c = x .- c0
    X = hcat(one, c)
    log_w = X * beta
    dens = plate(positions, totals) do k, t
        -(t - sum(exp.(log_w[rows[k]])))^2 / 2
    end
    return dens
end

@testset "plate_cell: an hcat design read at several rows of a cell" begin
    have = (:positions, :rows, :totals, :one, :x, :beta, :c0)
    k = prepare(plate_cell(_cell_ragged_design, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_ragged_design; have, want = :dens)
    function data(n)
        base = _cell_ragged_data(n)
        (; positions = collect(eachindex(base.rows)), base.rows, base.totals,
           one = ones(n), x = collect(range(0.5, 1.5; length = n)))
    end
    d = data(13)
    reference = full(d..., [0.2, -0.4], 0.3)
    @test [k(d..., [0.2, -0.4], 0.3, i) for i in d.positions] ≈ reference
    allocated(d) = (k(d..., [0.2, -0.4], 0.3, 2); @allocated k(d..., [0.2, -0.4], 0.3, 2))
    @test allocated(data(12)) == allocated(data(120_000))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    result = try
        ad = prepare_ad(k, backend, d..., [0.2, -0.4], 0.3, 2; active = :beta)
        ad_value_and_gradient(ad, d..., [0.2, -0.4], 0.3, 2)
    catch err
        err
    end
    if result isa Exception
        @test_broken !(result isa Exception)
        @test nameof(typeof(result)) === :IllegalTypeAnalysisException
    else
        value, dbeta = result
        @test value ≈ reference[2]
        @test dbeta[2] ≈ _cell_central(b -> k(d..., [0.2, b], 0.3, 2), -0.4) rtol = 1e-6
    end
end

# A completed covariate read through gathers, the shape of a missing-value
# completion: drawn entries `vcat(drawn_free, z)` and a literal-padded
# `vcat(z, 0.0)` gathered onto the covariate's rows, a typed alias of the
# completion, and that alias gathered by two index vectors in one expression.
# Each runs at the rows the cell reads (snag `on-arbeitsplatza-6065a1ef`).
@kernel _cell_completion(y, observed, mask, lookup::Vector{Int}, free::Vector{Float64},
                         scale::Float64, z::Vector{Float64}, r1::Vector{Int},
                         r2::Vector{Int}) = begin
    drawn_free = exp.(free .* scale)
    missing_values = vcat(drawn_free, z)
    padded = vcat(z, 0.0)
    completed = observed .+ mask .* missing_values[lookup] .+ padded[lookup]
    typed::AbstractVector = completed
    eta = log.(typed[r1]) .+ log.(typed[r2])
    dens = plate(eta, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    return dens
end

# Group totals a plate computes through a shared index array (`log_w[rows[k]]`),
# gathered by group in the predictor the cell reads, as a mixture intensity
# sums a component's rows over each group: the plate runs at the groups read,
# and `log_w` at those groups' rows.
@kernel _cell_group_totals(y, positions::Vector{Int}, rows::Vector{Vector{Int}},
                           g::Vector{Int}, x, beta::Vector{Float64}) = begin
    log_w = x .* beta[1] .+ beta[2]
    totals = plate(positions) do k
        sum(exp.(log_w[rows[k]]))
    end
    mu = log.(totals[g])
    dens = plate(mu, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

# One value read at two row sets by two definitions: computed once per cell,
# at both sets of rows, with everything upstream of it.
@kernel _cell_shared_reads(y, x, r1::Vector{Int}, r2::Vector{Int}, a::Float64) = begin
    base = exp.(x .* a)
    first = base[r1] .* 2.0
    second = base[r2] .+ 1.0
    total = first .+ second
    dens = plate(total, y) do ti, yi
        -(yi - ti)^2 / 2
    end
    return dens
end

# Matrices stacked by `vcat` and read by a row gather.
@kernel _cell_stacked(y, A::Matrix{Float64}, B::Matrix{Float64}, g::Vector{Int}) = begin
    M = vcat(A, B)
    v = M[g, 2]
    dens = plate(v, y) do vi, yi
        -(yi - vi)^2 / 2
    end
    return dens
end

# A declaration that converts elements (`Vector{Float64}` of integer rows)
# keeps the whole value: its rows alone could not show the conversion.
@kernel _cell_converted(y, x::Vector{Int}, r::Vector{Int}) = begin
    d = x .* 2
    t::Vector{Float64} = d
    e = t[r] ./ 3
    dens = plate(e, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    return dens
end

# A number computed at a cell's rows and read by several readers has no rows to
# take: a dotted expression of numbers is a number, whichever reader reads it.
@kernel _cell_number_readers(y, x, z, a::Float64, b::Float64) = begin
    s = a .+ b
    l = x .* s
    m = z .+ s
    mu = l .+ m
    dens = plate(mu, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

# The same number read by a dotted operand and by the cell itself.
@kernel _cell_number_lane(y, x, a::Float64) = begin
    s = exp.(a)
    l = x .* s
    dens = plate(l, s, y) do li, si, yi
        -(yi - li)^2 / 2 - si
    end
    return dens
end

# ... by a `vcat` and by a dotted operand; the `vcat` reads no row of it in
# most cells.
@kernel _cell_number_part(y, x, lookup::Vector{Int}, u::Vector{Float64}, a::Float64) = begin
    s = exp.(a)
    padded = vcat(s, u)
    mu = padded[lookup] .+ x .* s
    dens = plate(mu, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

# A rank-0 array read through an alias has no rows either.
@kernel _cell_rank_zero(y, x, z, a) = begin
    s::AbstractArray = a
    l = x .* s
    m = z .+ s
    mu = l .+ m
    dens = plate(mu, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

@testset "plate_cell: vcat operands, typed aliases, several gather indices and index-array plates at the cell's rows, each value once" begin
    have = (:y, :observed, :mask, :lookup, :free, :scale, :z, :r1, :r2)
    k = prepare(plate_cell(_cell_completion, :dens; index = :i);
        have = (have..., :i), want = :dens_cell)
    full = prepare(_cell_completion; have, want = :dens)
    # The rows the tested cells read fall in the same operands at every size:
    # a cell reads `completed` at rows 10 and 16 (`r1`, `r2`), which look up a
    # free draw and the padding literal.
    function data(n)
        nz = max(2, n ÷ 2)
        lookup = [j == 16 ? nz + 1 : mod1(3j, 7) for j in 1:n]
        mask = Float64[isodd(j) for j in 1:n]
        (; y = cos.(1:2n), observed = 1.0 .+ (1 .- mask) .* collect(range(0.1, 0.9; length = n)),
           mask, lookup)
    end
    params(n) = (; free = collect(range(-0.5, 0.4; length = max(1, n ÷ 3))), scale = 0.7,
        z = collect(range(0.1, 0.6; length = max(2, n ÷ 2))))
    rows(n) = (; r1 = [mod1(5j, n) for j in 1:2n], r2 = [mod1(7j + 2, n) for j in 1:2n])
    d, p, r = data(15), params(15), rows(15)
    reference = full(d..., p..., r...)
    @test [k(d..., p..., r..., i) for i in eachindex(reference)] ≈ reference
    pushed = let lp = ReactiveKernels._lowering_plan(k.plan),
                 cells = ReactiveKernels._cell_pushdowns(lp)
        Set(String(cells.producer[c].outputs[1].name) for c in cells.pushed)
    end
    @test issubset(Set(["drawn_free", "missing_values", "padded", "completed", "typed",
        "eta"]), pushed)
    allocated(n) = let d = data(n), p = params(n), r = rows(n)
        k(d..., p..., r..., 2); @allocated k(d..., p..., r..., 2)
    end
    @test allocated(30) == allocated(30_000)
    # A cell's own reads are checked, as the whole program checks them.
    @test_throws BoundsError k(d..., p..., r..., 2 * 15 + 1)
    beyond = (; d..., lookup = [d.lookup[1:end-1]; length(p.z) + 2])
    @test_throws BoundsError full(beyond..., p..., r...)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 8), name in (:free, :scale, :z)
        ad = prepare_ad(k, backend, d..., p..., r..., i; active = name)
        value, dp = ad_value_and_gradient(ad, d..., p..., r..., i)
        @test value ≈ reference[i]
        for j in eachindex(getfield(p, name))
            e = getfield(p, name) isa Number ? 1.0 :
                setindex!(zero(getfield(p, name)), 1.0, j)
            @test dp[j] ≈ _cell_central(h -> k(d..., merge(p, NamedTuple{(name,)}(
                (getfield(p, name) .+ h .* e,)))..., r..., i), 0.0) atol = 1e-6
        end
    end
    # Stacked matrices: a row of `vcat(A, B)` is a row of `A` or of `B`, and
    # operands of different widths fail as the whole program does.
    sk = prepare(plate_cell(_cell_stacked, :dens; index = :i);
        have = (:y, :A, :B, :g, :i), want = :dens_cell)
    sfull = prepare(_cell_stacked; have = (:y, :A, :B, :g), want = :dens)
    stacked(n) = (; y = sin.(1:n), A = reshape(collect(range(0, 1; length = 3n)), n, 3),
        B = reshape(collect(range(-1, 0; length = 6)), 2, 3), g = [mod1(4j, n + 2) for j in 1:n])
    s = stacked(9)
    @test [sk(s..., i) for i in eachindex(s.y)] ≈ sfull(s...)
    salloc(n) = let s = stacked(n); sk(s..., 2); @allocated sk(s..., 2) end
    @test salloc(10) == salloc(10_000)
    narrow = (; s..., B = s.B[:, 1:2])
    @test_throws DimensionMismatch sfull(narrow...)
    @test_throws DimensionMismatch sk(narrow..., 2)
    # Group totals read through a shared index array, gathered by group.
    tk = prepare(plate_cell(_cell_group_totals, :dens; index = :i);
        have = (:y, :positions, :rows, :g, :x, :beta, :i), want = :dens_cell)
    tfull = prepare(_cell_group_totals; have = (:y, :positions, :rows, :g, :x, :beta),
        want = :dens)
    function totals_data(n)
        groups = max(2, n ÷ 4)
        rows = [Int[j for j in 1:n if mod1(j, groups) == k] for k in 1:groups]
        (; y = cos.(1:n), positions = collect(1:groups), rows,
           g = [mod1(3j, groups) for j in 1:n], x = collect(range(-1, 1; length = n)))
    end
    t, beta = totals_data(12), [0.4, -0.2]
    treference = tfull(t..., beta)
    @test [tk(t..., beta, i) for i in eachindex(t.y)] ≈ treference
    tpushed = let lp = ReactiveKernels._lowering_plan(tk.plan),
                  cells = ReactiveKernels._cell_pushdowns(lp)
        Set(String(cells.producer[c].outputs[1].name) for c in cells.pushed)
    end
    @test issubset(Set(["log_w", "totals", "mu"]), tpushed)
    talloc(n) = let t = totals_data(n); tk(t..., beta, 2); @allocated tk(t..., beta, 2) end
    @test talloc(16) == talloc(16_000)
    tad = prepare_ad(tk, backend, t..., beta, 5; active = :beta)
    tvalue, dbeta = ad_value_and_gradient(tad, t..., beta, 5)
    @test tvalue ≈ treference[5]
    for j in 1:2
        e = setindex!(zeros(2), 1.0, j)
        @test dbeta[j] ≈ _cell_central(h -> tk(t..., beta .+ h .* e, 5), 0.0) rtol = 1e-6
    end
    # A value read at two row sets is computed once, at both: one row check
    # per value computed at rows (`base`, `first`, `second`, `total`).
    rk = prepare(plate_cell(_cell_shared_reads, :dens; index = :i);
        have = (:y, :x, :r1, :r2, :a, :i), want = :dens_cell)
    rfull = prepare(_cell_shared_reads; have = (:y, :x, :r1, :r2, :a), want = :dens)
    shared(n) = (; y = sin.(1:n), x = collect(range(-1, 1; length = n)),
        r1 = [mod1(3j, n) for j in 1:n], r2 = [mod1(5j + 1, n) for j in 1:n])
    sr = shared(11)
    @test [rk(sr..., 0.4, i) for i in 1:11] ≈ rfull(sr..., 0.4)
    code = string(ReactiveKernels.code_expr(rk))
    @test length(findall("_cell_check_row", code)) == 4
    @test occursin("_cell_union_rows", code)
    ralloc(n) = let sr = shared(n); rk(sr..., 0.4, 2); @allocated rk(sr..., 0.4, 2) end
    @test ralloc(11) == ralloc(11_000)
    _, da = ad_value_and_gradient(prepare_ad(rk, backend, sr..., 0.4, 3; active = :a),
        sr..., 0.4, 3)
    @test da ≈ _cell_central(a -> rk(sr..., a, 3), 0.4) rtol = 1e-6
    # A converting declaration is computed whole, and still converts.
    ck = prepare(plate_cell(_cell_converted, :dens; index = :i);
        have = (:y, :x, :r, :i), want = :dens_cell)
    cfull = prepare(_cell_converted; have = (:y, :x, :r), want = :dens)
    c = (; y = cos.(1:6), x = collect(1:4), r = [1, 4, 2, 3, 3, 1])
    @test [ck(c..., i) for i in 1:6] ≈ cfull(c...)
    converted = let lp = ReactiveKernels._lowering_plan(ck.plan),
                    cells = ReactiveKernels._cell_pushdowns(lp)
        cells === nothing ? Set{String}() :
            Set(String(cells.producer[v].outputs[1].name) for v in cells.pushed)
    end
    @test !("t" in converted)
end

@testset "plate_cell: a number read by several readers of a cell" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    pushed(k) = let lp = ReactiveKernels._lowering_plan(k.plan),
                    cells = ReactiveKernels._cell_pushdowns(lp)
        Set(String(cells.producer[v].outputs[1].name) for v in cells.pushed)
    end
    function check(spec, have, data, p, names)
        k = prepare(plate_cell(spec, :dens; index = :i); have = (have..., :i), want = :dens_cell)
        full = prepare(spec; have, want = :dens)
        reference = full(data..., p...)
        @test [k(data..., p..., i) for i in eachindex(reference)] ≈ reference
        @test "s" in pushed(k)
        for i in (1, lastindex(reference)), name in names
            ad = prepare_ad(k, backend, data..., p..., i; active = name)
            value, dp = ad_value_and_gradient(ad, data..., p..., i)
            @test value ≈ reference[i]
            @test dp ≈ _cell_central(h -> k(data..., merge(p, NamedTuple{(name,)}(
                (getfield(p, name) + h,)))..., i), 0.0) rtol = 1e-6
        end
        k
    end
    grid(n) = (; y = cos.(1:n), x = sin.(1:n), z = collect(range(0.1, 1.0; length = n)))
    k = check(_cell_number_readers, (:y, :x, :z, :a, :b), grid(8), (; a = 0.3, b = 0.4), (:a, :b))
    allocated(n) = let d = grid(n)
        k(d..., 0.3, 0.4, 2); @allocated k(d..., 0.3, 0.4, 2)
    end
    @test allocated(30) == allocated(30_000)
    check(_cell_number_lane, (:y, :x, :a), (; y = cos.(1:8), x = sin.(1:8)), (; a = 0.3), (:a,))
    check(_cell_number_part, (:y, :x, :lookup, :u, :a),
        (; y = cos.(1:8), x = sin.(1:8), lookup = [1, 2, 3, 2, 1, 3, 3, 1], u = [0.5, -0.2]),
        (; a = 0.3), (:a,))
    d = grid(8)
    scalar = prepare(plate_cell(_cell_number_readers, :dens; index = :i);
        have = (:y, :x, :z, :a, :b, :i), want = :dens_cell)
    zero_rank = prepare(plate_cell(_cell_rank_zero, :dens; index = :i);
        have = (:y, :x, :z, :a, :i), want = :dens_cell)
    @test "s" in pushed(zero_rank)
    @test [zero_rank(d..., fill(0.7), i) for i in 1:8] ≈ [scalar(d..., 0.3, 0.4, i) for i in 1:8]
end

# A gather straight from an inline `vcat`, alone and inside a dotted
# completion, as one expression (snag `inline-vcat-gath-bb73ae09`): the cell
# lowering outlines the `vcat` into a value of its own, so the cell computes
# both at its rows, as their two-statement spelling (`stacked = vcat(...)`,
# `stacked[order]`) does. A completion also read whole stays as written.
@kernel _cell_inline_gather(y, observed, z, order::Vector{Int}, s::Float64) = begin
    drawn = exp.(z .* s)
    completed = (vcat(observed, drawn))[order]
    dens = plate(completed, y) do ci, yi
        -(yi - ci)^2 / 2
    end
    return dens
end

@kernel _cell_inline_masked(y, observed, mask, z, lookup::Vector{Int}, s::Float64) = begin
    drawn = exp.(z .* s)
    completed = observed .+ mask .* vcat(drawn, z)[lookup]
    dens = plate(completed, y) do ci, yi
        -(yi - ci)^2 / 2
    end
    return dens
end

@kernel _cell_inline_whole(y, observed, z, order::Vector{Int}, s::Float64) = begin
    drawn = exp.(z .* s)
    completed = (vcat(observed, drawn))[order]
    total = sum(completed)
    dens = plate(completed, y) do ci, yi
        -(yi - ci)^2 / 2 + total
    end
    return dens
end

@testset "plate_cell: a gather from an inline vcat runs at the cell's rows" begin
    gathered(n) = let nobs = n ÷ 2
        (; y = cos.(1:n), observed = collect(range(0.1, 0.9; length = nobs)),
           z = collect(range(-0.5, 0.4; length = n - nobs)), order = collect(n:-1:1))
    end
    masked(n) = (; y = cos.(1:n), observed = collect(range(0.1, 0.9; length = n)),
        mask = Float64[isodd(j) for j in 1:n], z = collect(range(-0.5, 0.4; length = n)),
        lookup = [mod1(3j, 2n) for j in 1:n])
    outlined(k) = ReactiveKernels._cell_outlined_pushdowns(
        ReactiveKernels._lowering_plan(k.plan))
    pushed(k) = let (_, cells) = outlined(k)
        cells === nothing ? Set{String}() :
            Set(String(cells.producer[v].outputs[1].name) for v in cells.pushed)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (spec, have, data) in ((_cell_inline_gather, (:y, :observed, :z, :order), gathered),
                               (_cell_inline_masked, (:y, :observed, :mask, :z, :lookup), masked))
        k = prepare(plate_cell(spec, :dens; index = :i); have = (have..., :s, :i),
            want = :dens_cell)
        full = prepare(spec; have = (have..., :s), want = :dens)
        d = data(10)
        reference = full(d..., 0.7)
        @test [k(d..., 0.7, i) for i in eachindex(reference)] ≈ reference
        @test issubset(Set(["drawn", "completed_part1", "completed"]), pushed(k))
        allocated(n) = let d = data(n); k(d..., 0.7, 2); @allocated k(d..., 0.7, 2) end
        @test allocated(20) == allocated(20_000)
        @test_throws BoundsError k(d..., 0.7, 11)
        for i in (1, 7)
            ad = prepare_ad(k, backend, d..., 0.7, i; active = :s)
            value, ds = ad_value_and_gradient(ad, d..., 0.7, i)
            @test value ≈ reference[i]
            @test ds ≈ _cell_central(s -> k(d..., s, i), 0.7) atol = 1e-8
        end
    end
    # Read whole by `sum`, the completion is computed whole: nothing is outlined.
    k = prepare(plate_cell(_cell_inline_whole, :dens; index = :i);
        have = (:y, :observed, :z, :order, :s, :i), want = :dens_cell)
    full = prepare(_cell_inline_whole; have = (:y, :observed, :z, :order, :s), want = :dens)
    d = gathered(10)
    @test [k(d..., 0.7, i) for i in 1:10] ≈ full(d..., 0.7)
    lp = ReactiveKernels._lowering_plan(k.plan)
    @test first(ReactiveKernels._cell_outlined_pushdowns(lp)) === lp
end

# A value read at its own position through several batched arguments (snag
# `form-value-compu-c1e0965c`): the outputs of one `@plate for` loop are one
# plate each, over a domain of its own, and compose into the cell that reads
# them, so the cell reads `c` through both domains; a plate gathered by a
# reader reads it through its two arguments. Either way `c` is computed at the
# rows read, as `xi`, read through one domain, always was.
@kernel _cell_two_lanes(y, d1::UnitRange{Int}, d2::UnitRange{Int}, z::Vector{Float64},
                        s::Float64) = begin
    c = exp.(z .* s)
    xi = z .+ s
    a2 = plate(d1) do i
        log(c[i]) - xi[i]
    end
    a3 = plate(d2) do i
        (1 - c[i]) * s
    end
    dens = plate(y, a2, a3) do yi, u, v
        -(yi - u - v)^2 / 2
    end
    return dens
end

@kernel _cell_two_lane_plate(y, d1::UnitRange{Int}, d2::UnitRange{Int}, z::Vector{Float64},
                             k::Vector{Int}, s::Float64) = begin
    c = exp.(z .* s)
    a = plate(d1, d2) do i, j
        c[i] - c[j] * s
    end
    m = a[k]
    dens = plate(m, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

# Literal-position reads `e[1]` of a value that declares no type, its type
# inferred from its producer (`e = exp.(w .* s)` holds numbers).
@kernel _cell_literal_reads(y, x::Vector{Float64}, w::Vector{Float64}, k::Vector{Int},
                            s::Float64) = begin
    e = exp.(w .* s)
    p = 1.0 ./ (1.0 .+ exp.(x .* s))
    mix = p .* e[1] .+ (1.0 .- p) .* e[2]
    m = mix[k]
    dens = plate(m, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    return dens
end

@testset "plate_cell: values read through several domains, and literal reads of an untyped value" begin
    pushed(k) = let (_, cells) = ReactiveKernels._cell_outlined_pushdowns(
                        ReactiveKernels._lowering_plan(k.plan))
        cells === nothing ? Set{String}() :
            Set(String(cells.producer[v].outputs[1].name) for v in cells.pushed)
    end
    lanes(n) = (; y = cos.(1:n), d1 = 1:n, d2 = 2:(n + 1),
        z = collect(range(-0.5, 0.4; length = n + 1)))
    plated(n) = (; lanes(n)..., k = [mod1(3j, n) for j in 1:n])
    literal(n) = (; y = cos.(1:n), x = sin.(1:n), w = [0.2, -0.3, 0.1],
        k = [mod1(5j, n) for j in 1:n])
    plain = AutoEnzyme(; mode = Enzyme.Reverse)
    for (spec, data, rows, backend) in (
            (_cell_two_lanes, lanes, ["c", "xi"], plain),
            (_cell_two_lane_plate, plated, ["c", "a", "m"], plain),
            (_cell_literal_reads, literal, ["mix", "p", "m"], plain))
        have = keys(data(4))
        k = prepare(plate_cell(spec, :dens; index = :i); have = (have..., :s, :i),
            want = :dens_cell)
        full = prepare(spec; have = (have..., :s), want = :dens)
        d = data(10)
        reference = full(d..., 0.7)
        @test [k(d..., 0.7, i) for i in eachindex(reference)] ≈ reference
        @test issubset(Set(rows), pushed(k))
        allocated(n) = let d = data(n); k(d..., 0.7, 2); @allocated k(d..., 0.7, 2) end
        @test allocated(20) == allocated(20_000)
        @test_throws BoundsError k(d..., 0.7, 11)
        for i in (1, 7)
            ad = prepare_ad(k, backend, d..., 0.7, i; active = :s)
            value, ds = ad_value_and_gradient(ad, d..., 0.7, i)
            @test value ≈ reference[i]
            @test ds ≈ _cell_central(s -> k(d..., s, i), 0.7) atol = 1e-8
        end
    end
end

# The outputs of one `@plate for` loop that read different cell statements, as
# a BRM cell loop computes several observations' arguments (snag
# `sibling-only-pla-2b3df69e`): a cell of one output computes what its own
# statements read, at its rows, and nothing only a sibling output reads.
@kernel _cell_siblings(a::Vector{Float64}, b::Vector{Float64}, ra::Vector{Vector{Int}},
                       rb::Vector{Vector{Int}}, s::Float64) = begin
    la = log.(a)
    lb = log.(b)
    @plate for i in eachindex(ra, rb)
        x = sum(exp.(la[ra[i]]))
        y = sum(exp.(lb[rb[i]]))
        out_x[i] = x * s
        out_y[i] = y * s
        out_xy[i] = x + y
    end
    return (out_x, out_y, out_xy)
end

# The same work as one shared cell returning a tuple, each value a projection
# `t[k]`: the shape RKPPL emits for a loop whose values share cell work. A cell
# of one value's reader slices the shared cell to that entry and takes none of
# the other entries' operands.
@kernel _cell_shared_tuple(a::Vector{Float64}, b::Vector{Float64},
                           ra::Vector{Vector{Int}}, rb::Vector{Vector{Int}},
                           y::Vector{Float64}, z::Vector{Float64}, s::Float64) = begin
    la = log.(a)
    lb = log.(b)
    shared = plate(ra, rb) do r1, r2
        x = sum(exp.(la[r1]))
        w = sum(exp.(lb[r2]))
        first_value = x * s
        second_value = x + w
        (first_value, second_value)
    end
    m1 = plate(shared) do t
        t[1]
    end
    m2 = plate(shared) do t
        t[2]
    end
    dy = plate(m1, y) do mi, yi
        -(yi - mi)^2 / 2
    end
    dz = plate(m2, z) do mi, zi
        -(zi - mi)^2 / 2
    end
    return (dy, dz)
end

@testset "plate_cell: a cell of one value computes nothing only its sibling values read" begin
    data(n) = (; a = collect(range(1.0, 2.0; length = n)),
        b = collect(range(3.0, 4.0; length = n)),
        ra = [[1, 2], [n - 1, n], [3]], rb = [[2], [n], [1, 4]])
    plain = AutoEnzyme(; mode = Enzyme.Reverse)
    shown(k) = Set(String(st.value) for st in partition_locality(k)
                   if st.status !== :input && st.status !== :data)
    rows(d, active) = (active === :a ? d.ra : d.rb)[2]
    # The outputs of one loop, the index arrays bound as a model binds them.
    full = prepare(_cell_siblings)
    for (j, want, own, active) in ((1, :out_x, ["la"], :a), (2, :out_y, ["lb"], :b),
                                   (3, :out_xy, ["la", "lb"], :a))
        spec = plate_cell(_cell_siblings, want; index = :c, locality = :error)
        cell(d) = prepare(spec; have = (:a, :b, :ra, :rb, :s, :c),
                          want = Symbol(want, :_cell), bound = (; ra = d.ra, rb = d.rb))
        d = data(10)
        k = cell(d)
        @test shown(k) == Set(own)
        reference = full(d..., 0.5)[j]
        @test [k(d.a, d.b, 0.5, c) for c in eachindex(reference)] == reference
        allocated(n) = let d = data(n), k = cell(d)
            k(d.a, d.b, 0.5, 2); @allocated k(d.a, d.b, 0.5, 2)
        end
        @test allocated(20) == allocated(20_000)
        value, gradient = ad_value_and_gradient(
            prepare_ad(k, plain, d.a, d.b, 0.5, 2; active), d.a, d.b, 0.5, 2)
        @test value == reference[2]
        expected = zeros(10)
        expected[rows(d, active)] .= want === :out_xy ? 1.0 : 0.5
        @test gradient ≈ expected
    end
    # One shared cell returning a tuple.
    y, z = [0.1, 0.2, 0.3], [1.0, 2.0, 3.0]
    have = (:a, :b, :ra, :rb, :y, :z, :s)
    full = prepare(_cell_shared_tuple; have, want = (:dy, :dz))
    for (j, want, own) in ((1, :dy, ["la"]), (2, :dz, ["la", "lb"]))
        k = prepare(plate_cell(_cell_shared_tuple, want; index = :c, locality = :error);
                    have = (have..., :c), want = Symbol(want, :_cell))
        @test shown(k) == Set(own)
        d = data(10)
        reference = full(d..., y, z, 0.5)[j]
        @test [k(d..., y, z, 0.5, c) for c in eachindex(reference)] == reference
        allocated(n) = let d = data(n)
            k(d..., y, z, 0.5, 2); @allocated k(d..., y, z, 0.5, 2)
        end
        @test allocated(20) == allocated(20_000)
        value, gradient = ad_value_and_gradient(
            prepare_ad(k, plain, d..., y, z, 0.5, 2; active = :a), d..., y, z, 0.5, 2)
        @test value == reference[2]
        x = sum(d.a[d.ra[2]])
        expected = zeros(10)
        expected[d.ra[2]] .= j == 1 ? (y[2] - 0.5x) * 0.5 :
            z[2] - x - sum(d.b[d.rb[2]])
        @test gradient ≈ expected
    end
end

# ReactiveKernelsPPL unpacks a packed parameter vector into blocks as
# `view(u, lo:hi)` and `reshape(flat, n, k)`. A block read at a cell's rows is
# computed, as those rows, from the packed positions the rows hold, so a
# subject's cell reads its own coordinates only (decision
# `ReactiveKernels:snag.partition-graph-6306f756/decisions/2026-10-30T11-52-01-648-08uci2h`,
# option 1, increment 1).
@kernel _cell_packed(u::AbstractVector{Float64}, g::AbstractVector{Int},
                     w::AbstractVector{Float64}) = begin
    a::Float64 = u[1]
    zflat::AbstractVector{Float64} = view(u, 2:11)
    Z::AbstractMatrix{Float64} = reshape(zflat, 5, 2)
    tau::Float64 = u[12]
    R = Z * [1.0 0.5; 0.0 1.0]
    log_k = a .+ w .* tau .+ R[g, 1]
    log_v = R[g, 2]
    dens = plate(log_k, log_v, w) do lk, lv, wi
        -(wi - exp(lk))^2 / 2 - lv^2 / 2
    end
    total = sum(dens)
    return total
end
# The same with the bounds and dimensions as scalar inputs.
@kernel _cell_packed_inputs(u::AbstractVector{Float64}, g::AbstractVector{Int},
                            w::AbstractVector{Float64}, lo::Int, hi::Int, n::Int) = begin
    a::Float64 = u[1]
    zflat::AbstractVector{Float64} = u[lo:hi]
    Z::AbstractMatrix{Float64} = reshape(zflat, n, 2)
    log_k = a .+ w .+ Z[g, 1]
    dens = plate(log_k, w) do lk, wi
        -(wi - exp(lk))^2 / 2
    end
    total = sum(dens)
    return total
end
# Every dimension an input: `reshape(zflat, n, k)` is a bare exact call, so it
# keeps Base's `reshape` as its operation rather than authored source.
@kernel _cell_packed_all_inputs(u::AbstractVector{Float64}, g::AbstractVector{Int},
                                w::AbstractVector{Float64}, lo::Int, hi::Int, n::Int, k::Int) = begin
    a::Float64 = u[1]
    zflat::AbstractVector{Float64} = view(u, lo:hi)
    Z::AbstractMatrix{Float64} = reshape(zflat, n, k)
    log_k = a .+ w .+ Z[g, 1]
    dens = plate(log_k, w) do lk, wi
        -(wi - exp(lk))^2 / 2
    end
    total = sum(dens)
    return total
end
_cell_packed_data(m) = (; u = [0.3; [0.1 * ((k * 7) % 5 - 2) for k in 1:10]; 0.7],
    g = [1 + (i - 1) % 5 for i in 1:m], w = [sin(i / 3) for i in 1:m])

@testset "plate_cell: a reshape whose dimensions are all inputs keeps its row form" begin
    have = (:u, :g, :w, :lo, :hi, :n, :k)
    spec = plate_cell(_cell_packed_all_inputs, :dens; index = :i, locality = :error)
    full = prepare(_cell_packed_all_inputs; have, want = :dens)
    d = _cell_packed_data(9)
    for kernel in (prepare(spec; have = (have..., :i), want = :dens_cell),
            prepare(spec; have = (have..., :i), want = :dens_cell, bound = (; lo = 2, hi = 11, n = 5, k = 2)))
        report = partition_locality(kernel)
        status(name) = only(e.status for e in report if e.value === name)
        @test status(:zflat) === :rows && status(:Z) === :rows
        @test all(e.status !== :whole for e in report)
    end
    k = prepare(spec; have = (have..., :i), want = :dens_cell)
    # One preparation serves every shape of the block.
    for (n, m) in ((5, 2), (2, 5), (10, 1))
        g = [1 + (i - 1) % n for i in 1:9]
        @test [k(d.u, g, d.w, 2, 11, n, m, i) for i in 1:9] ≈ full(d.u, g, d.w, 2, 11, n, m)
        # A cell reads the packed position of its own row of the first column.
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), d.u, g, d.w, 2, 11, n, m, 3; active = :u)
        gradient = similar(d.u)
        value, _ = ad_value_and_gradient!(ad, gradient, d.u, g, d.w, 2, 11, n, m, 3)
        @test value ≈ full(d.u, g, d.w, 2, 11, n, m)[3]
        @test findall(!iszero, gradient) == [1, 1 + g[3]]
        for j in (1, 1 + g[3])
            @test gradient[j] ≈ _cell_central(h -> k(d.u .+ h .* (eachindex(d.u) .== j),
                g, d.w, 2, 11, n, m, 3), 0.0) atol = 1e-6
        end
    end
end

# A matrix assembled from the rows a plate computes, its sizes the lengths of data.
@kernel _cell_stacked_rows(a::Vector{Float64}, b::Vector{Float64}, w::Vector{Float64},
                           columns, labels) = begin
    rows = plate(a) do ai
        ai .* b
    end
    k = length(columns)
    n = length(labels)
    c = ReactiveKernels._stack_rows(rows, k, n)
    level = c[:, 1] .+ c[:, 2]
    dens = plate(level, w) do l, wi
        -(wi - l)^2 / 2
    end
end
@testset "plate_cell: a matrix assembled from rows keeps its row form" begin
    have = (:a, :b, :w, :columns, :labels)
    b = [1.0, -2.0, 0.5]
    function cell(m)
        a, w = [0.1 * i for i in 1:m], [sin(i / 3) for i in 1:m]
        k = prepare(plate_cell(_cell_stacked_rows, :dens; index = :i, locality = :error);
            have = (have..., :i), want = :dens_cell, bound = (; columns = b, labels = 1:m))
        a, w, k
    end
    a, w, k = cell(9)
    @test all(e.status !== :whole for e in partition_locality(k))
    full = prepare(_cell_stacked_rows; have, want = :dens)
    @test [k(a, b, w, i) for i in 1:9] ≈ full(a, b, w, b, 1:9)
    @test full(a, b, w, b, 1:9) ≈ [-(w[i] - a[i] * (b[1] + b[2]))^2 / 2 for i in 1:9]
    allocated(m) = ((a, w, k) = cell(m); k(a, b, w, 2); @allocated k(a, b, w, 2))
    @test allocated(10) == allocated(10_000)
end

@testset "plate types: an operand inferred as bottom has no axes to type" begin
    # The cell of an empty plate, whose element access can only throw.
    @test ReactiveKernels._plate_array_type(Float64, Val(()), Vector{Float64}, Union{}) === Any
    @test ReactiveKernels._plate_array_type(Float64, Val(()), Vector{Float64}) === Vector{Float64}
end

@testset "plate_cell: packed blocks (a literal range view and a reshape) read at the cell's rows" begin
    spec = plate_cell(_cell_packed, :dens; index = :i, locality = :error)
    k = prepare(spec; have = (:u, :g, :w, :i), want = :dens_cell)
    full = prepare(_cell_packed; have = (:u, :g, :w), want = :dens)
    for m in (12, 400)
        d = _cell_packed_data(m)
        @test [k(d.u, d.g, d.w, i) for i in 1:m] ≈ full(d.u, d.g, d.w)
    end
    allocated(m) = (d = _cell_packed_data(m); k(d.u, d.g, d.w, 2); @allocated k(d.u, d.g, d.w, 2))
    @test allocated(10) == allocated(10_000)
    report = partition_locality(k)
    status(name) = only(e.status for e in report if e.value === name)
    @test status(:zflat) === :rows && status(:Z) === :rows && status(:R) === :rows
    @test status(:log_k) === :rows && status(:log_v) === :rows
    @test status(:a) === :scalar && status(:tau) === :scalar && status(:u) === :input
    @test all(e.status !== :whole for e in report)
    d = _cell_packed_data(15)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), d.u, d.g, d.w, 2; active = :u)
    gradient = similar(d.u)
    value, _ = ad_value_and_gradient!(ad, gradient, d.u, d.g, d.w, 2)
    @test value ≈ full(d.u, d.g, d.w)[2]
    for j in eachindex(d.u)
        @test gradient[j] ≈ _cell_central(h -> k(d.u .+ h .* (eachindex(d.u) .== j),
            d.g, d.w, 2), 0.0) atol = 1e-6
    end
    # `a`, row `g[2]` of both columns of `Z` (packed after `a`), and `tau`.
    @test findall(!iszero, gradient) == [1, 1 + d.g[2], 6 + d.g[2], 12]
    bound = prepare(spec; have = (:u, :g, :w, :i), want = :dens_cell, bound = (; d.g, d.w))
    @test [bound(d.u, i) for i in 1:15] ≈ full(d.u, d.g, d.w)
    # The cell's own reads and the positions a row holds are bounds-checked.
    @test_throws BoundsError k(d.u, d.g, d.w, 16)
    @test_throws BoundsError k(d.u, [6; d.g[2:end]], d.w, 1)

    spec = plate_cell(_cell_packed_inputs, :dens; index = :i, locality = :error)
    k = prepare(spec; have = (:u, :g, :w, :lo, :hi, :n, :i), want = :dens_cell)
    full = prepare(_cell_packed_inputs; have = (:u, :g, :w, :lo, :hi, :n), want = :dens)
    d = _cell_packed_data(9)
    @test [k(d.u, d.g, d.w, 2, 11, 5, i) for i in 1:9] ≈ full(d.u, d.g, d.w, 2, 11, 5)
    allocated(m) = (d = _cell_packed_data(m); k(d.u, d.g, d.w, 2, 11, 5, 2);
                    @allocated k(d.u, d.g, d.w, 2, 11, 5, 2))
    @test allocated(10) == allocated(10_000)
    @test all(e.status !== :whole for e in partition_locality(k))
end

# A value with no row form that a cell reads at its rows is computed whole in
# every cell. Preparation names it instead of staying silent: `locality =
# :error` refuses, `:warn` warns once per process, `:ignore` evaluates as
# before. The rule (decision `08uci2h` above): a value that every reader of the
# evaluation needs only at some rows is computed only at those rows, or it is a
# violation, named with its producer's source and the reader that asked.
_cell_opaque_field(x, s) = s .* cumsum(x)
_cell_opaque_walk(y) = cumsum(y)
@kernel _cell_opaque(x::AbstractVector{Float64}, s::Float64, w::AbstractVector{Float64}) = begin
    field::Vector{Float64} = _cell_opaque_field(x, s)
    eta = field .+ w
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
@kernel _cell_cascade(x::AbstractVector{Float64}, s::Float64, w::AbstractVector{Float64}) = begin
    field::Vector{Float64} = _cell_opaque_field(x, s)
    walk::Vector{Float64} = _cell_opaque_walk(field)
    eta = walk .+ w
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
# Values the evaluation genuinely needs whole are shared, never refused: a
# total (`sum(x)`), the right operand of a product (`A * x`), a scalar. A
# scalar's type must be known (declared, or inferred from concrete inputs):
# an untyped value with no row form may be an array computed whole, and is
# refused as such, naming the declaration that settles it.
@kernel _cell_shared(x::AbstractVector{Float64}, w::AbstractVector{Float64},
                     A::Matrix{Float64}) = begin
    s::Float64 = sum(x)
    scaled = x .* s
    v = A * x
    eta = scaled .+ v .+ w
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: locality — a value computed whole though read at rows is refused by name" begin
    have = (:x, :s, :w, :i)
    # refused: the cell would read every row of `field` (decision `08uci2h`, option 1)
    err = try
        prepare(plate_cell(_cell_opaque, :dens; index = :i, locality = :error);
                have, want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test err.cell === :dens_cell
    @test [v.value for v in err.violations] == [:field]
    @test only(err.violations).reason === :no_form
    @test only(err.violations).reader === :eta
    message = sprint(showerror, err)
    @test occursin("`field` is computed whole", message)
    @test occursin("_cell_opaque_field(x, s)", message)
    @test occursin("by `eta`", message)
    # `:warn` names it once per process; the cell still evaluates.
    warned = @test_logs (:warn, r"computes a value whole") prepare(
        plate_cell(_cell_opaque, :dens; index = :i, locality = :warn); have, want = :dens_cell)
    @test_logs prepare(plate_cell(_cell_opaque, :dens; index = :i, locality = :warn);
                       have, want = :dens_cell)
    silent = @test_logs prepare(plate_cell(_cell_opaque, :dens; index = :i, locality = :ignore);
                                have, want = :dens_cell)
    x, w = [1.0, 2.0, 3.0], [0.1, 0.2, 0.3]
    full = prepare(_cell_opaque; have = (:x, :s, :w), want = :dens)(x, 0.5, w)
    @test [warned(x, 0.5, w, i) for i in 1:3] ≈ full
    @test [silent(x, 0.5, w, i) for i in 1:3] ≈ full
    report = partition_locality(warned)
    entry(name) = only(e for e in report if e.value === name)
    @test entry(:field).status === :whole && entry(:field).reason === :no_form
    @test entry(:eta).status === :rows
    @test entry(:x).status === :input && entry(:s).status === :input
    # The default reads the project preference, `:warn` unless set.
    @test ReactiveKernels._cell_locality_preference() === :warn
    @test_throws ArgumentError plate_cell(_cell_opaque, :dens; index = :i, locality = :loud)

    # Only the root of a cascade is refused; the report marks the rest.
    err = try
        prepare(plate_cell(_cell_cascade, :dens; index = :i, locality = :error);
                have, want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test [v.value for v in err.violations] == [:walk]
    k = prepare(plate_cell(_cell_cascade, :dens; index = :i, locality = :ignore);
                have, want = :dens_cell)
    report = partition_locality(k)
    @test entry(:walk).status === :whole && entry(:walk).reason === :no_form
    @test entry(:field).status === :whole && entry(:field).reason === :cascade
    @test entry(:field).reader === :walk

    # Shared values are not violations.
    k = prepare(plate_cell(_cell_shared, :dens; index = :i, locality = :error);
                have = (:x, :w, :A, :i), want = :dens_cell)
    report = partition_locality(k)
    @test entry(:x).status === :input && entry(:s).status === :scalar
    @test entry(:v).status === :rows && entry(:scaled).status === :rows
    @test entry(:eta).status === :rows
    @test all(e.status !== :whole for e in report)
    A = [1.0 0.0 0.5; 0.0 1.0 0.0; 0.2 0.0 1.0]
    @test [k(x, w, A, i) for i in 1:3] ≈
        prepare(_cell_shared; have = (:x, :w, :A), want = :dens)(x, w, A)
    # A kernel without cells reports nothing.
    @test isempty(partition_locality(prepare(_cell_shared; have = (:x, :w, :A), want = :dens)))

    # A scalar whose type inference cannot prove is refused with that reason.
    @kernel _cell_untyped(x::AbstractVector{Float64}, w::AbstractVector{Float64}) = begin
        s = sum(x)
        eta = w .* s
        dens = plate(eta, w) do ei, wi
            -(wi - ei)^2 / 2
        end
        total = sum(dens)
        return total
    end
    err = try
        prepare(plate_cell(_cell_untyped, :dens; index = :i, locality = :error);
                have = (:x, :w, :i), want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test only(err.violations).value === :s && only(err.violations).reason === :untyped
    @test occursin("its type is not known to be a number", sprint(showerror, err))
end

# A non-centred group effect `B = Z * C` read by two columns, one of them only
# behind a value with no row form (snag `partition-locali-a856f493`: BRM's
# correlated subject effect read by CL and V, CL behind an undotted `-CL`).
# `rb` asks for `B` at rows, so `B` and `Z` are pushed; `ra` is computed whole
# behind `walk`, so the fixpoint drops `B`, then `Z`. Both are cascades of
# `walk`, not roots of their own: their shapes are known.
@kernel _cell_dropped_cascade(u::AbstractVector{Float64}, C::AbstractMatrix{Float64},
                              g::AbstractVector{Int}, w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:8)
    Z::AbstractMatrix{Float64} = reshape(zflat, 4, 2)
    B = Z * C
    ra = B[:, 1]
    rb = B[:, 2]
    a = exp.(ra[g])
    walk::Vector{Float64} = _cell_opaque_walk(a)
    eta = walk .+ rb[g]
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
# The same with the root given a row form (a dotted negation): every value
# above runs at the cell's rows.
@kernel _cell_dropped_rows(u::AbstractVector{Float64}, C::AbstractMatrix{Float64},
                           g::AbstractVector{Int}, w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:8)
    Z::AbstractMatrix{Float64} = reshape(zflat, 4, 2)
    B = Z * C
    ra = B[:, 1]
    rb = B[:, 2]
    a = exp.(ra[g])
    eta = .-a .+ rb[g]
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end

# The same `B` read whole by a number that the row computation reads: every
# cell reads all of `s`, so it needs `B` whole (todo `1adg55r`).
@kernel _cell_dropped_scalar(u::AbstractVector{Float64}, C::AbstractMatrix{Float64},
                             g::AbstractVector{Int}, w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:8)
    Z::AbstractMatrix{Float64} = reshape(zflat, 4, 2)
    B = Z * C
    rb = B[:, 2]
    s::Float64 = sum(B)
    eta = rb[g] .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: locality — a value dropped behind a whole reader is that reader's cascade" begin
    have = (:u, :C, :g, :w, :i)
    u = [0.1 * ((k * 7) % 5 - 1.5) + 0.02 * k for k in 1:8]
    C = [1.0 0.0; 0.4 0.8]
    g = [1, 3, 2, 4, 1, 3]
    w = [0.2, -0.1, 0.4, 0.3, -0.2, 0.1]
    err = try
        prepare(plate_cell(_cell_dropped_cascade, :dens; index = :i, locality = :error);
                have, want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    # Only the root is refused: before, `B` and `Z` were named as roots too,
    # "the value's full shape is not known at rows".
    @test [v.value for v in err.violations] == [:walk]
    @test !occursin("full shape is not known", sprint(showerror, err))
    k = prepare(plate_cell(_cell_dropped_cascade, :dens; index = :i, locality = :ignore);
                have, want = :dens_cell)
    report = partition_locality(k)
    entry(name) = only(e for e in report if e.value === name)
    @test entry(:walk).status === :whole && entry(:walk).reason === :no_form
    @test entry(:B).status === :whole && entry(:B).reason === :cascade && entry(:B).reader === :ra
    @test entry(:Z).status === :whole && entry(:Z).reason === :cascade && entry(:Z).reader === :B
    @test entry(:ra).status === :whole && entry(:ra).reason === :cascade
    full = prepare(_cell_dropped_cascade; have = (:u, :C, :g, :w), want = :dens)(u, C, g, w)
    @test [k(u, C, g, w, i) for i in eachindex(w)] ≈ full

    # Control: with a row form for the root, `B` and `Z` run at rows.
    rows = prepare(plate_cell(_cell_dropped_rows, :dens; index = :i, locality = :error);
                   have, want = :dens_cell)
    report = partition_locality(rows)
    @test all(e.status !== :whole for e in report)
    @test only(e for e in report if e.value === :B).status === :rows
    @test only(e for e in report if e.value === :Z).status === :rows
    full = prepare(_cell_dropped_rows; have = (:u, :C, :g, :w), want = :dens)(u, C, g, w)
    @test [rows(u, C, g, w, i) for i in eachindex(w)] ≈ full
end

# Without its declaration, `s` may be an array computed whole: refused as such.
@kernel _cell_dropped_untyped(u::AbstractVector{Float64}, C::AbstractMatrix{Float64},
                              g::AbstractVector{Int}, w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:8)
    Z::AbstractMatrix{Float64} = reshape(zflat, 4, 2)
    B = Z * C
    rb = B[:, 2]
    s = sum(B)
    eta = rb[g] .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end

# A number that reads a value only at positions does not need it whole. `a`
# has no row form (`cumsum`) and `ra = a[g]` asks for it at rows, so with a
# literal (`a[1]`, also inside `exp(a[1])`) or a scalar-index (`a[k]`) read `a`
# stays a violation; `sum(a)` needs all of it.
@kernel _cell_number_literal(u::AbstractVector{Float64}, g::AbstractVector{Int},
                             w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:4)
    a::AbstractVector{Float64} = cumsum(zflat)
    ra = a[g]
    s::Float64 = a[1]
    eta = ra .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    return sum(dens)
end
@kernel _cell_number_inline(u::AbstractVector{Float64}, g::AbstractVector{Int},
                            w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:4)
    a::AbstractVector{Float64} = cumsum(zflat)
    ra = a[g]
    s::Float64 = exp(a[1])
    eta = ra .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    return sum(dens)
end
@kernel _cell_number_index(u::AbstractVector{Float64}, k::Int, g::AbstractVector{Int},
                           w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:4)
    a::AbstractVector{Float64} = cumsum(zflat)
    ra = a[g]
    s::Float64 = a[k]
    eta = ra .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    return sum(dens)
end
@kernel _cell_number_sum(u::AbstractVector{Float64}, g::AbstractVector{Int},
                         w::AbstractVector{Float64}) = begin
    zflat::AbstractVector{Float64} = view(u, 1:4)
    a::AbstractVector{Float64} = cumsum(zflat)
    ra = a[g]
    s::Float64 = sum(a)
    eta = ra .+ s
    dens = plate(eta, w) do ei, wi
        -(wi - ei)^2 / 2
    end
    return sum(dens)
end

@testset "plate_cell: locality — a value a number reads whole is shared, though a reader at rows reads the number" begin
    have = (:u, :C, :g, :w, :i)
    u = [0.1 * ((k * 7) % 5 - 1.5) + 0.02 * k for k in 1:8]
    C = [1.0 0.0; 0.4 0.8]
    g = [1, 3, 2, 4, 1, 3]
    w = [0.2, -0.1, 0.4, 0.3, -0.2, 0.1]
    # `B` is pushed for `rb` and dropped for `s = sum(B)`, a number that
    # `eta = rb[g] .+ s` reads at every row. The evaluation needs `B` whole
    # (as for `sum(x)` of an input): `:shared`, not a violation. Before, `B`
    # was refused, "the value's full shape is not known at rows".
    scalar = prepare(plate_cell(_cell_dropped_scalar, :dens; index = :i, locality = :error);
                     have, want = :dens_cell)
    report = partition_locality(scalar)
    entry(name) = only(e for e in report if e.value === name)
    @test all(e.status !== :whole for e in report)
    @test entry(:s).status === :scalar
    @test entry(:B).status === :shared && entry(:B).reason === :needed_whole
    @test entry(:Z).status === :shared && entry(:Z).reason === :needed_whole
    @test entry(:rb).status === :rows && entry(:eta).status === :rows
    full = prepare(_cell_dropped_scalar; have = (:u, :C, :g, :w), want = :dens)(u, C, g, w)
    @test [scalar(u, C, g, w, i) for i in eachindex(w)] ≈ full

    # Control: the same `s` undeclared is refused, as `s` itself, `:untyped`.
    err = try
        prepare(plate_cell(_cell_dropped_untyped, :dens; index = :i, locality = :error);
                have, want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test [(v.value, v.reason) for v in err.violations] == [(:s, :untyped)]

    # A number reading `a` only at positions leaves `a`, which has no row
    # form, a violation: with one, `a` at rows would serve the read.
    refused(spec, have) = try
        prepare(plate_cell(spec, :dens; index = :i, locality = :error); have, want = :dens_cell)
        nothing
    catch e
        e
    end
    for (spec, have) in ((_cell_number_literal, (:u, :g, :w, :i)),
                         (_cell_number_inline, (:u, :g, :w, :i)),
                         (_cell_number_index, (:u, :k, :g, :w, :i)))
        err = refused(spec, have)
        @test err isa PartitionLocalityError
        @test [(v.value, v.reason) for v in err.violations] == [(:a, :no_form)]
    end
    # `sum(a)` needs all of `a`: shared.
    reduced = prepare(plate_cell(_cell_number_sum, :dens; index = :i, locality = :error);
                      have = (:u, :g, :w, :i), want = :dens_cell)
    @test only(e for e in partition_locality(reduced) if e.value === :a).status === :shared
    full = prepare(_cell_number_sum; have = (:u, :g, :w), want = :dens)(u, g, w)
    @test [reduced(u, g, w, i) for i in eachindex(w)] ≈ full
end

# The grouped field BRM emits for `hsgp(x; by = g)`: `vec(sum(PHI .* rows;
# dims = 2))` over the whole rows `scaled_z[g, :]` of `scaled_z = z .*
# transpose(weights)` (snag `run-brm-s-full-g-2dc0667a`). Three producers run
# at a cell's rows: a reduction over the axes other than the first (alone,
# under `vec` or under `dropdims`), a gather `A[I, :]` of whole rows, and a
# transposed vector (one row, read whole). Before, the reduction had no row
# form and `locality = :error` refused the cell.
@kernel _cell_field(PHI::Matrix{Float64}, z::Matrix{Float64}, omega2::Vector{Float64},
                    sigma::Float64, rho::Float64, g::Vector{Int},
                    y::Vector{Float64}) = begin
    weights = plate(omega2) do w2
        sigma * (rho * sqrt(2pi))^0.5 * exp(-0.25 * rho^2 * w2)
    end
    scaled_z = z .* transpose(weights)
    rows = scaled_z[g, :]
    value = vec(sum(PHI .* rows; dims = 2))
    dens = plate(value, y) do v, yi
        -(yi - v)^2 / 2
    end
    total = sum(dens)
    return total
end
function _cell_field_data(n; G = 4, B = 3)
    PHI = [sin(0.3 * i * b) for i in 1:n, b in 1:B]
    z = [0.1 * ((g * 7 + b * 3) % 5 - 2) + 0.05 for g in 1:G, b in 1:B]
    omega2 = [(b * pi / 2)^2 for b in 1:B]
    g = [mod1(i, G) for i in 1:n]
    y = [cos(i / 3) for i in 1:n]
    (PHI, z, omega2, 0.8, 1.3, g, y)
end
const _CELL_FIELD_HAVE = (:PHI, :z, :omega2, :sigma, :rho, :g, :y)
# The same producers written otherwise: a reduced matrix read by column, a
# `dropdims`, a `maximum`, an adjoint operand and `prod` over two axes of a cube.
@kernel _cell_reductions(X::Matrix{Float64}, Q::Array{Float64,3}, w::Vector{Float64},
                         y::Vector{Float64}) = begin
    S = sum(X .* w'; dims = 2)
    m = dropdims(maximum(X; dims = 2); dims = 2)
    p = vec(prod(Q; dims = (2, 3)))
    eta = S[:, 1] .+ m .+ p
    dens = plate(eta, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
# refused: `vec` of a cube reduced over its second axis only interleaves the
# rows (the rank known, `:operands`); a matrix's transpose reads columns.
@kernel _cell_vec_cube(Q::Array{Float64,3}, y::Vector{Float64}) = begin
    v = vec(sum(Q; dims = 2))
    dens = plate(v, y) do vi, yi
        -(yi - vi)^2 / 2
    end
    total = sum(dens)
    return total
end
@kernel _cell_transposed_matrix(M::Matrix{Float64}, y::Vector{Float64}) = begin
    T = transpose(M)
    eta = T[:, 1] .+ y
    dens = plate(eta, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
# An operand of unknown rank passes the analysis; the window checks the shape.
@kernel _cell_vec_untyped(Q, y::Vector{Float64}) = begin
    v = vec(sum(Q; dims = 2))
    dens = plate(v, y) do vi, yi
        -(yi - vi)^2 / 2
    end
    total = sum(dens)
    return total
end

@testset "plate_cell: a row-wise reduction, whole-row gathers and a transposed vector run at the cell's rows" begin
    args = _cell_field_data(12)
    PHI, z, omega2, sigma, rho, g, y = args
    full = prepare(_cell_field; have = _CELL_FIELD_HAVE, want = :dens)
    dens = full(args...)
    k = prepare(plate_cell(_cell_field, :dens; index = :i, locality = :error);
                have = (_CELL_FIELD_HAVE..., :i), want = :dens_cell)
    @test all(k(args..., i) ≈ dens[i] for i in eachindex(dens))
    report = partition_locality(k)
    entry(name) = only(e for e in report if e.value === name)
    @test entry(:value).status === :rows && entry(:rows).status === :rows
    @test entry(:scaled_z).status === :rows
    @test entry(:weights).status === :shared          # one row, read whole
    @test entry(:z).status === :input && entry(:PHI).status === :input
    @test all(e.status !== :whole for e in report)
    # The cell's cost does not grow with the rows of the field.
    allocated(n) = (a = _cell_field_data(n); k(a..., 3); @allocated k(a..., 3))
    @test allocated(10) == allocated(10_000)
    # Native Reverse on the weights `z`: the gradient is exact and reads the
    # cell's group's row of `z` only.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for i in (1, 6, 12)
        ad = prepare_ad(k, backend, args..., i; active = :z)
        value, dz = ad_value_and_gradient(ad, args..., i)
        @test value ≈ dens[i]
        for c in CartesianIndices(z)
            e = zeros(size(z)); e[c] = 1.0
            @test dz[c] ≈ _cell_central(h -> full(PHI, z .+ h .* e, omega2, sigma, rho, g, y)[i],
                                        0.0) atol = 1e-6
        end
        @test findall(r -> any(!iszero, dz[r, :]), axes(z, 1)) == [g[i]]
    end

    # The other spellings: a reduced matrix read by column, `dropdims`,
    # `maximum`, an adjoint and a two-axis `prod`.
    n = 12
    X = [0.1 * i + 0.2 * j for i in 1:n, j in 1:3]
    Q = [0.9 + 0.01 * (i + j + l) for i in 1:n, j in 1:2, l in 1:2]
    w = [0.5, -0.25, 1.0]
    full = prepare(_cell_reductions; have = (:X, :Q, :w, :y), want = :dens)(X, Q, w, y)
    k = prepare(plate_cell(_cell_reductions, :dens; index = :i, locality = :error);
                have = (:X, :Q, :w, :y, :i), want = :dens_cell)
    @test all(k(X, Q, w, y, i) ≈ full[i] for i in 1:n)
    report = partition_locality(k)
    @test entry(:S).status === :rows && entry(:m).status === :rows && entry(:p).status === :rows
    @test entry(:eta).status === :rows && entry(:w).status === :input
    @test all(e.status !== :whole for e in report)

    # refused by name, with the reason.
    err = try
        prepare(plate_cell(_cell_vec_cube, :dens; index = :i, locality = :error);
                have = (:Q, :y, :i), want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test only(err.violations).value === :v && only(err.violations).reason === :operands
    err = try
        prepare(plate_cell(_cell_transposed_matrix, :dens; index = :i, locality = :error);
                have = (:M, :y, :i), want = :dens_cell)
        nothing
    catch e
        e
    end
    @test err isa PartitionLocalityError
    @test only(err.violations).value === :T && only(err.violations).reason === :operands

    # An operand of unknown rank: the row form holds for a matrix, and a cube
    # whose `vec` would interleave rows is refused by the window, naming the axis.
    k = prepare(plate_cell(_cell_vec_untyped, :dens; index = :i, locality = :error);
                have = (:Q, :y, :i), want = :dens_cell)
    @test all(e.status !== :whole for e in partition_locality(k))
    Qm = [0.1 * i + 0.3 * j for i in 1:n, j in 1:2]
    full = prepare(_cell_vec_untyped; have = (:Q, :y), want = :dens)(Qm, y)
    @test all(k(Qm, y, i) ≈ full[i] for i in 1:n)
    err = try
        k(Q, y, 2)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("axis 3 has length 2", sprint(showerror, err))
end

# A product reads its right operand whole, whether the operand is named or an
# inline expression: `z * transpose(tau .* L)` keeps a column of the product at
# the cell's rows, as `Lt = transpose(tau .* L); z * Lt` does. Before, the
# inline operand left the product's shape unknown at rows (`:unshaped`), so
# `locality = :error` refused the cell (todo `1i376yb`, from snag
# `partition-locali-a856f493`). The product's left factor `z` is read at the
# cell's group row only.
@kernel _cell_inline_operand(z::Matrix{Float64}, tau::Vector{Float64},
                             L::Matrix{Float64}, g::Vector{Int},
                             y::Vector{Float64}) = begin
    b = z * transpose(tau .* L)
    first_column = b[:, 1]
    eta = first_column[g]
    dens = plate(eta, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
@kernel _cell_named_operand(z::Matrix{Float64}, tau::Vector{Float64},
                            L::Matrix{Float64}, g::Vector{Int},
                            y::Vector{Float64}) = begin
    Lt = transpose(tau .* L)
    b = z * Lt
    first_column = b[:, 1]
    eta = first_column[g]
    dens = plate(eta, y) do ei, yi
        -(yi - ei)^2 / 2
    end
    total = sum(dens)
    return total
end
function _cell_operand_data(n; G = 4)
    z = [0.1 * ((r * 7 + c * 3) % 5 - 2) + 0.05 * c for r in 1:G, c in 1:2]
    tau = [0.7, 1.3]
    L = [1.0 0.0; 0.6 0.8]
    g = [mod1(3i, G) for i in 1:n]
    y = [cos(i / 3) for i in 1:n]
    (z, tau, L, g, y)
end

@testset "plate_cell: a product's inline right operand is read whole and keeps the product at rows" begin
    have = (:z, :tau, :L, :g, :y)
    args = _cell_operand_data(12)
    z, tau, L, g, y = args
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for kernel in (_cell_inline_operand, _cell_named_operand)
        full = prepare(kernel; have, want = :dens)
        dens = full(args...)
        @test dens ≈ [-(y[i] - (z * transpose(tau .* L))[g[i], 1])^2 / 2 for i in eachindex(y)]
        k = prepare(plate_cell(kernel, :dens; index = :i, locality = :error);
                    have = (have..., :i), want = :dens_cell)
        @test all(k(args..., i) ≈ dens[i] for i in eachindex(dens))
        report = partition_locality(k)
        entry(name) = only(e for e in report if e.value === name)
        @test entry(:b).status === :rows && entry(:first_column).status === :rows
        @test all(e.status !== :whole for e in report)
        # The cell's cost does not grow with the groups of `z`.
        allocated(G) = (a = _cell_operand_data(12; G); k(a..., 3); @allocated k(a..., 3))
        @test allocated(4) == allocated(4_000)
        # Native Reverse on `z` and `tau`: exact, and only the cell's group's row
        # of `z` is read.
        for i in (1, 6, 12)
            ad = prepare_ad(k, backend, args..., i; active = (:z, :tau))
            value, (dz, dtau) = ad_value_and_gradient(ad, args..., i)
            @test value ≈ dens[i]
            for c in CartesianIndices(z)
                e = zeros(size(z)); e[c] = 1.0
                @test dz[c] ≈ _cell_central(h -> full(z .+ h .* e, tau, L, g, y)[i], 0.0) atol = 1e-6
            end
            for c in eachindex(tau)
                e = zeros(2); e[c] = 1.0
                @test dtau[c] ≈ _cell_central(h -> full(z, tau .+ h .* e, L, g, y)[i], 0.0) atol = 1e-6
            end
            @test findall(r -> any(!iszero, dz[r, :]), axes(z, 1)) == [g[i]]
        end
    end
end

# A number among a `vcat`'s operands is that number, whichever number it is: an
# integer is never the position of an input (snag `cell-vcat-litera-04f008d6`).
# `0` and `3` are no input's position; `1` and `2` are those of `a` and `b`. The
# float spellings were always right and pin that nothing else moved.
const _CELL_LITERAL_VCATS = map(enumerate(((:a, 0), (:a, 1), (:a, 3), (:a, 0.0), (:a, 1.0),
        (1, :a), (0, :a), (:a, :b, 0), (:a, :b, 1), (:a, :b, 2), (:a, 1, :b),
        (1, 2, 3), (0, 1.5, 3)))) do (n, operands)
    name = Symbol(:_cell_literal_vcat_, n)
    @eval @kernel $name(y, lookup::Vector{Int}, a::Vector{Float64}) = begin
        b = a .* 2.0
        padded = vcat($(operands...))
        mu = padded[lookup]
        dens = plate(mu, y) do mi, yi
            -(yi - mi)^2 / 2
        end
        return dens
    end
    (; spec = getfield(@__MODULE__, name), operands)
end

_cell_literal_case(operands) = only(c for c in _CELL_LITERAL_VCATS if c.operands === operands)

@kernel _cell_literal_ints(y, lookup::Vector{Int}, n::Vector{Int}) = begin
    padded = vcat(n, 0)
    mu = padded[lookup]
    dens = plate(mu, y) do mi, yi
        mi
    end
    return dens
end

@testset "plate_cell: a number among vcat operands is that number" begin
    have = (:y, :lookup, :a)
    a = [0.7, 0.2]
    stack(operands, a) = vcat(map(o -> o === :a ? a : o === :b ? 2 .* a : o, operands)...)
    cell(spec) = prepare(plate_cell(spec, :dens; index = :i); have = (have..., :i),
        want = :dens_cell)
    @testset "vcat($(join(case.operands, ", ")))" for case in _CELL_LITERAL_VCATS
        stacked = stack(case.operands, a)
        height = length(stacked)
        lookup = [height:-1:1; 1:height]
        y = cos.(eachindex(lookup))
        full = prepare(case.spec; have, want = :dens)
        k = cell(case.spec)
        reference = -(y .- stacked[lookup]) .^ 2 ./ 2
        @test full(y, lookup, a) ≈ reference
        @test [k(y, lookup, a, i) for i in eachindex(y)] ≈ reference
        # The last row is the operands' own: a read past it fails as the whole
        # program's does, rather than falling in a second copy of an input.
        beyond = [lookup[1:end-1]; height + 1]
        @test_throws BoundsError full(y, beyond, a)
        @test_throws BoundsError k(y, beyond, a, length(y))
    end

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    @testset "gradient of vcat($(join(operands, ", ")))" for operands in ((:a, 1), (1, :a), (:a, :b, 2))
        k = cell(_cell_literal_case(operands).spec)
        stacked = stack(operands, a)
        lookup = collect(eachindex(stacked))
        y = cos.(lookup)
        for i in lookup
            ad = prepare_ad(k, backend, y, lookup, a, i; active = :a)
            value, da = ad_value_and_gradient(ad, y, lookup, a, i)
            @test value ≈ -(y[i] - stacked[i])^2 / 2
            for j in eachindex(a)
                e = setindex!(zero(a), 1.0, j)
                @test da[j] ≈ _cell_central(h -> k(y, lookup, a .+ h .* e, i), 0.0) atol = 1e-6
            end
        end
    end

    # The literal costs no row: the `vcat` still runs at the rows the cell reads.
    k = cell(_cell_literal_case((:a, 1)).spec)
    pushed = let lp = ReactiveKernels._lowering_plan(k.plan),
                 cells = ReactiveKernels._cell_pushdowns(lp)
        Set(String(cells.producer[c].outputs[1].name) for c in cells.pushed)
    end
    @test "padded" in pushed
    allocated(n) = let a = collect(range(0.1, 0.6; length = n)), lookup = [n + 1, 1, 2]
        k(cos.(1:3), lookup, a, 1); @allocated k(cos.(1:3), lookup, a, 1)
    end
    @test allocated(30) == allocated(30_000)

    # Its type joins the operands' as `vcat`'s does: integers stay integers.
    n = [7, 8]
    lookup = [3, 1, 2]
    ints = prepare(plate_cell(_cell_literal_ints, :dens; index = :i);
        have = (:y, :lookup, :n, :i), want = :dens_cell)
    @test [ints(zeros(3), lookup, n, i) for i in 1:3] == [0, 7, 8]
    @test ints(zeros(3), lookup, n, 1) isa Int
end
