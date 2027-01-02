module JAXSingleEntryRowsTests
using ReactiveKernels, Test
include("jax_python.jl")

# A row of one entry beside a longer row in a nested plate repeats its entry, as in Julia (todo
# jax-source-a-row-05vqmat). The nested plate took the length of its first row: the padded
# layouts summed too few entries without an error, and the packed ones counted too few.
const Rows = Vector{Vector{Float64}}
const V = Vector{Float64}
@kernel direct_sum(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t; v = plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
@kernel direct_rows(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t; plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end; end
    f = reduce(vcat, w)
    total = sum(f .* (1:length(f))) + sum(length.(w) .^ 2)
end
# One side is computed from the parameters, and the other is data.
@kernel computed_sum(p::V, a::Rows, y::Rows) = begin
    z = plate(a, p) do x, t; x .* t; end
    w = plate(z, y, p) do l, o, t; v = plate(l, o, Ref(t)) do m, e, s; e * exp(-m^2) * s + m; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
# Three rows, and a later plate that reads the rows of an earlier one.
@kernel computed_twice(p::V, a::Rows, y::Rows) = begin
    z = plate(a, p) do x, t; x .* t; end
    u = plate(y, z) do o, l; plate(o, l) do e, m; e + m; end; end
    w = plate(u, z, y) do r, l, o; v = plate(r, l, o) do i, m, e; i * exp(-m^2) + e * m; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
@kernel computed_pair(p::V, a::Rows, y::Rows) = begin
    c = plate(a, p) do x, t; (x .* t, x .+ t); end
    w = plate(y, c) do o, l; v = plate(o, l[1], l[2]) do e, m, i; e * exp(-m^2) + m * i; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
# The nested plate runs for some cells only, so its rows have to fit in those cells only.
@kernel under_branch(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t
        if t > 0
            v = plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end
            sum(v) * t
        else
            t^2
        end
    end
    total = sum(w .* (1:length(w)))
end
# Two nested plates over the same rows in the other order, and a dotted call over them.
@kernel two_plates(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t
        u = plate(o, l) do e, m; e + m^2; end
        v = plate(l, o, Ref(t)) do m, e, s; e * exp(-m^2) * s + m; end
        sum(u .* l) * t + sum(v) + length(u)
    end
    total = sum(w .* (1:length(w)))
end
# A vector that all cells share, and rows that an index selects.
@kernel beside_vector(p::V, b::V, y::Rows) = begin
    w = plate(y, p, Ref(b)) do o, t, c; v = plate(o, c, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
@kernel selected_sum(p::V, k::Vector{Int}, a::Rows, y::Rows) = begin
    z = plate(a, p) do x, t; x .* t; end
    w = plate(y, k, Ref(z)) do o, i, r; v = plate(o, r[i]) do e, m; e * exp(-m^2) + m; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
# A plate with no prepared rows of its own stands between the two.
@kernel plate_between(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t
        c = plate(1:2, Ref(o)) do j, r; r .* j; end
        v = plate(c, Ref(l)) do m, q
            u = plate(m, q, Ref(t)) do e, i, s; e * exp(-i^2) * s + i; end
            sum(u)
        end
        sum(v)
    end
    total = sum(w .* (1:length(w)))
end
# A scan repeats no entry: Julia refuses sequences of different lengths.
@kernel scanned_rows(p::V, a::Rows, y::Rows) = begin
    w = plate(a, y, p) do l, o, t
        q = scan(l, o, Ref(t); init = 0.0) do s, m, e, g; n = s * m + e * g; (n, n); end
        sum(q)
    end
    total = sum(w .* (1:length(w)))
end
@kernel scanned_computed(p::V, a::Rows, y::Rows) = begin
    z = plate(a, p) do x, t; x .* t; end
    h = plate(y, z) do o, l; q = scan(o, l; init = 0.0) do s, e, m; n = s * m + e; (n, n * m); end; q; end
    f = reduce(vcat, h)
    total = sum(f .* (1:length(f)))
end
# Code after a nested plate reads its rows beside the first row it runs over, or beside another.
@kernel beside_first(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t
        u = plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end
        sum(u .* o) + sum(u .* o .- o) * t
    end
    total = sum(w .* (1:length(w)))
end
@kernel beside_other(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, l, t
        u = plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end
        sum(u .* l)
    end
    total = sum(w .* (1:length(w)))
end
# The rows of a nested plate one after the other.
@kernel joined_rows(p::V, a::Rows, y::Rows) = begin
    u = plate(y, a, p) do o, l, t; plate(o, l, Ref(t)) do e, m, s; e * exp(-m^2) * s + m; end; end
    f = reduce(vcat, u)
    total = sum(f .* (1:length(f)))
end

const P3 = [0.7, -0.4, 1.3]
const PAIRS, WIDE, GAP = [[1.0, 2.0], [0.4, 0.9], [-0.2, 0.3]], [[0.5], [0.6, 0.7], [0.2, 0.1, -0.3, 0.4]], [[0.5], Float64[], [0.2, 0.1, -0.3, 0.4]]
const SINGLES = [[0.8], [-0.6], [0.5]]
const MISFIT, SECOND = [[0.8, 0.1, 0.5], [-0.6, 0.2], [0.5, 0.7]], [[0.8, 0.1], [-0.6, 0.2, 0.9], [0.5, 0.7]]
const LAYOUTS = (:padded, :groups, :chains, :rounds)
const ABOVE = (direct_sum, direct_rows, computed_sum, computed_twice, computed_pair, under_branch, two_plates)
const CASES = NamedTuple[]
for kernel in ABOVE, (a, y) in ((SINGLES, WIDE), (PAIRS, SINGLES), (GAP, SINGLES), (PAIRS, PAIRS))
    push!(CASES, (; kernel, have = (:p, :a, :y), args = (P3, a, y)))
end
for (a, y) in ((SINGLES, WIDE), (PAIRS, SINGLES), (PAIRS, PAIRS))
    push!(CASES, (; kernel = plate_between, have = (:p, :a, :y), args = (P3, a, y)))
end
# Only one entry repeats: other lengths that differ are an error in Julia, where the plate runs.
for kernel in ABOVE
    push!(CASES, (; kernel, have = (:p, :a, :y), args = (P3, PAIRS, MISFIT), raises = "DimensionMismatch"))
end
for kernel in (scanned_rows, scanned_computed), y in (SINGLES, MISFIT, PAIRS)
    case = (; kernel, have = (:p, :a, :y), args = (P3, PAIRS, y))
    push!(CASES, y === PAIRS ? case : (; case..., raises = "DimensionMismatch"))
end
push!(CASES, (; kernel = under_branch, have = (:p, :a, :y), args = (P3, PAIRS, SECOND)))
for (b, y) in (([0.3, -0.2, 0.9], SINGLES), ([0.3], WIDE))
    push!(CASES, (; kernel = beside_vector, have = (:p, :b, :y), args = (P3, b, y)))
end
# The last two have one row in `a`, which the plate over `p` repeats, so the host knows one length
# where the device has three.
for (k, a, y) in (([3, 1, 2], WIDE, SINGLES), ([3, 3, 1], SINGLES, WIDE), ([3, 1, 2], SINGLES[1:1], WIDE),
                  ([3, 1, 2], PAIRS[1:1], SINGLES))
    push!(CASES, (; kernel = selected_sum, have = (:p, :k, :a, :y), args = (P3, k, a, y)))
end

@testset "jax_source: a row of one entry beside a longer row" begin
    # `prepare_data` decides whether the rows fit, so a call copies no flag from the device.
    for kernel in (direct_sum, direct_rows, computed_sum, computed_twice, computed_pair, scanned_rows, scanned_computed),
        layout in (:padded, :groups)
        src = string(jax_source(kernel; have = (:p, :a, :y), want = :total, data = (:a, :y), plate_layout = layout))
        @test !occursin("_rk_check(", src)
    end
    if !rk_jax_available()
        @test_skip false
    else
        runs = [(; c, layout, src = jax_source(c.kernel; c.have, want = :total, data = Base.tail(c.have), plate_layout = layout))
                for c in CASES for layout in LAYOUTS]
        got = rk_jax_evaluate_cases([(; r.src, r.c.args, grad = true, prepare = true) for r in runs])
        @testset "$(r.c.kernel), $(Base.tail(r.c.args)), $(r.layout)" for (r, g) in zip(runs, got)
            native = prepare(r.c.kernel; r.c.have, want = :total)
            if haskey(r.c, :raises)
                @test_throws DimensionMismatch native(r.c.args...)
                @test occursin(r.c.raises, get(g, :error, ""))
                continue
            end
            @test haskey(g, :value) && isapprox(g.value, native(r.c.args...); rtol = 1e-12)
            @test haskey(g, :grad) && isapprox(collect(g.grad),
                rk_fd_gradient(v -> native(v, Base.tail(r.c.args)...), r.c.args[1]); rtol = 1e-6, atol = 1e-8)
        end
    end
end

# A module exported without `data = ...` knows no row length before a call. A row of one entry
# repeats there too. No call compares the lengths of the plate's or the scan's rows, which would
# slow every call with rows that fit, so such a module also runs on a JAX release in every mode.
# Rows that do not fit give a number there where both tables are stored equally wide, which is no
# result to test. JAX refuses other widths by itself, and the module reads NaN for such rows.
const UNBOUND = (direct_sum, computed_sum, computed_twice, computed_pair, beside_first)
# A plate in a branch is written like a dotted call, which compares the lengths in the call.
const COMPARED = (under_branch,)
const SCANS = (scanned_rows,)
# Joining a plate's rows needs the positions of one table's entries. A module without bound data
# has none, so these kernels are not exported that way yet.
const JOINED = (direct_rows, scanned_computed, joined_rows)
# A module with one table bound takes the other one padded, with its lengths and the positions of
# its entries.
const HALF_BOUND = raw"""
import importlib.util, sys
import numpy as np
def padded(rows):
    lengths = np.array([len(r) for r in rows])
    values = np.array([list(r) + [r[-1]] * (lengths.max() - len(r)) for r in rows])
    return values, lengths, np.flatnonzero(np.arange(values.shape[1]) < lengths[:, None])
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location("half_bound", path + ".py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    p, a, y = eval(open(path + ".txt").read())
    a, lengths, flat = padded(a)
    print(float(module.kernel(np.array(p), a, a_lengths=lengths, a_flat=flat, **module.prepare_data(y))))
"""
function evaluate_half_bound(cases)
    root = mktempdir()
    paths = map(enumerate(cases)) do (k, c)
        path = joinpath(root, "case_$k")
        write(path * ".py", string(c.src)); write(path * ".txt", "[$P3, $(c.a), $(c.y)]")
        path
    end
    write(joinpath(root, "driver.py"), HALF_BOUND)
    parse.(Float64, readlines(`$RK_JAX_PYTHON $(joinpath(root, "driver.py")) $paths`))
end
const MODES = ((;), (; runtime_checks = :nan, rejecting = (:kernel,)), (; runtime_checks = :checkify))
@testset "jax_source: a row of one entry without bound data" begin
    unbound(kernel; kwargs...) = jax_source(kernel; have = (:p, :a, :y), want = :total, kwargs...)
    for kernel in (UNBOUND..., SCANS...), mode in MODES
        src = unbound(kernel; mode...)
        @test !occursin("_rk_check(", string(src))
        @test !any(contains("git+"), jax_requirements(src))
    end
    # One table alone tells `prepare_data` nothing of the other one's rows.
    for kernel in (UNBOUND..., SCANS..., JOINED...), layout in (:padded, :groups)
        @test !occursin("_rk_check(", string(unbound(kernel; plate_layout = layout, data = (:y,))))
    end
    # Beside another row than the first, the dotted call compares the lengths, as it always did.
    @test occursin("_rk_check(", string(unbound(beside_other)))
    if !rk_jax_available()
        @test_skip false
    else
        cases(kernels, layouts, tables) = [(; kernel, layout, args = (P3, a, y), src = unbound(kernel; plate_layout = layout))
                                           for kernel in kernels for layout in layouts for (a, y) in tables]
        runs = [cases((UNBOUND..., COMPARED..., beside_other), (:padded, :chains, :rounds),
                      ((SINGLES, WIDE), (PAIRS, SINGLES), (GAP, SINGLES), (PAIRS, PAIRS)));
                cases(SCANS, (:padded, :chains, :rounds), ((PAIRS, PAIRS),))]
        misfits = cases(UNBOUND, (:padded,), ((PAIRS, MISFIT), (MISFIT, PAIRS)))
        refused = cases(COMPARED, (:padded,), ((PAIRS, MISFIT), (MISFIT, PAIRS)))
        got = rk_jax_evaluate_cases([(; r.src, r.args, grad = true, prepare = false) for r in [runs; misfits; refused]])
        @testset "$(r.kernel), $(Base.tail(r.args)), $(r.layout)" for (r, g) in zip(runs, got)
            native = prepare(r.kernel; have = (:p, :a, :y), want = :total)
            @test haskey(g, :value) && isapprox(g.value, native(r.args...); rtol = 1e-12)
            @test haskey(g, :grad) && isapprox(collect(g.grad),
                rk_fd_gradient(v -> native(v, Base.tail(r.args)...), r.args[1]); rtol = 1e-6, atol = 1e-8)
        end
        for (r, g) in zip(misfits, got[length(runs)+1:end])
            @test_throws DimensionMismatch prepare(r.kernel; have = (:p, :a, :y), want = :total)(r.args...)
            @test isnan(get(g, :value, 0.0))
        end
        for (r, g) in zip(refused, got[length(runs)+length(misfits)+1:end])
            @test_throws DimensionMismatch prepare(r.kernel; have = (:p, :a, :y), want = :total)(r.args...)
            @test occursin("DimensionMismatch", get(g, :error, ""))
        end
        # With one table bound, the joined rows are read with its lengths. Where the other table's
        # longer row sets the length, there is no room for its entries, and the rows read as NaN.
        half = [(; table, layout, src = jax_source(joined_rows; have = (:p, :a, :y), want = :total, data = (:y,), plate_layout = layout),
                   a, y) for layout in (:padded, :groups) for (table, a, y) in
                ((:fits, PAIRS, PAIRS), (:repeats, SINGLES, WIDE), (:longer, WIDE, SINGLES), (:misfit, PAIRS, MISFIT))]
        got_half = evaluate_half_bound(half)
        @testset "joined rows, one table bound, $(r.table), $(r.layout)" for (r, g) in zip(half, got_half)
            if r.table in (:fits, :repeats)
                @test isapprox(g, prepare(joined_rows; have = (:p, :a, :y), want = :total)(P3, r.a, r.y); rtol = 1e-12)
            else
                @test isnan(g)
            end
        end
    end
end
end
