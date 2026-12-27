module PlateInvariantHoistingTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, Enzyme, DifferentiationInterface, MutatingFunctions
import ReactiveKernelsJS

isdefined(@__MODULE__, :rk_jax_available) || include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel repeated(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = exp(-t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel varying(y::Vector{Float64}, t::Vector{Float64}) = begin
    cells = plate(y, t) do yi, ti
        scale = exp(-ti)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel chained(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, t) do yi, ti
        x = yi + 1.0
        shift = ti + 2.0
        scale = exp(-shift)
        x * scale
    end
    total::Float64 = sum(cells)
end

@kernel guarded(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(t)) do yi, t
        scale = t > 0.0 ? exp(-t) : log(-t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

# Throwing shared work (`log(sigma)`) following a pure nonthrowing per-row
# computation (`z = (yi - mu) / sigma`) must hoist across every backend while
# keeping native SIMD vectorization intact.
@kernel norm_like(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        z = (yi - mu) / sigma
        -0.5 * z^2 - log(sigma)
    end
    total::Float64 = sum(cells)
end

@kernel checked(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = log(t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel selected(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        yi > 0.0 ? yi * log(t) : 0.0
    end
    total::Float64 = sum(cells)
end

# Throwing shared work after a throwing per-row computation must preserve
# first-cell error order in every backend.
@kernel norm_like_computed_mu(X::Matrix{Float64}, y::Vector{Float64},
                              beta::Vector{Float64}, sigma::Float64) = begin
    mu = X * beta
    cells = plate(y, mu) do yi, mi
        z = (yi - mi) / sigma
        -0.5 * z * z - log(sigma)
    end
    total::Float64 = sum(cells)
end

@kernel ordered(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = yi < 0.0 ? throw(ArgumentError("negative row")) : yi
        scale = log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end

@kernel nested_outer(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        scale = exp(-t)
        inner = plate(xs) do xi
            xi * scale
        end
        sum(inner)
    end
    total::Float64 = sum(cells)
end

@kernel nested_inner(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        inner = plate(xs) do xi
            scale = exp(-t)
            xi * scale
        end
        sum(inner)
    end
    total::Float64 = sum(cells)
end

const NATIVE_CALLS = Ref(0)
counted_log(x) = (NATIVE_CALLS[] += 1; log(x))
counted_exp(x) = (NATIVE_CALLS[] += 1; exp(x))

@kernel norm_like_counted(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        z = (yi - mu) / sigma
        -0.5 * z^2 - counted_log(sigma)
    end
    total::Float64 = sum(cells)
end

@kernel ordered_counted(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = yi < 0.0 ? throw(ArgumentError("negative row")) : yi
        scale = counted_log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end

# A pure per-row statement that may throw (`log(yi)`) ahead of throwing shared
# work (`log(sigma)`): the first cell runs up to the shared work ahead of the
# cell loop (`late_prologue`), and the loop stays a vector loop.
@kernel log_prefix(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        ly = log(yi)
        -0.5 * ((ly - mu) / sigma)^2 - log(sigma) - ly
    end
    total::Float64 = sum(cells)
end

# The same with a per-row statement that has an effect, which runs once per
# cell: the shared work stays at the first cell inside the loop.
@kernel log_prefix_counted(y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        ly = counted_log(yi)
        -0.5 * ((ly - mu) / sigma)^2 - log(sigma) - ly
    end
    total::Float64 = sum(cells)
end

# An array read ahead of throwing shared work, as a group lookup is.
@kernel lookup_prefix(y::Vector{Float64}, g::Vector{Int}, alpha::Vector{Float64},
                      sigma::Float64) = begin
    cells = plate(y, g, Ref(alpha)) do yi, gi, a
        mu = a[gi]
        -0.5 * ((yi - mu) / sigma)^2 - log(sigma)
    end
    total::Float64 = sum(cells)
end

# The rows read a gathered view of an argument declared abstract, as RKPPL
# reads a group effect `z::AbstractVector{Float64}` through `z[group]`
# (todo 1fiwb9o).
@kernel gathered_view_prefix(z::AbstractVector{Float64}, g::Vector{Int}, y::Vector{Float64},
                             sd::Float64, sigma::Float64) = begin
    zg = view(z, g)
    cells = plate(y, zg) do yi, zi
        mi = sd * zi
        -0.5 * ((yi - mi) / sigma)^2 - log(sigma)
    end
    total::Float64 = sum(cells)
end

# Shared work behind a statement of a cell that holds a plate. The statement
# ahead reads one entry (`nested_late_entry`), raises on its own condition
# (`nested_late_ordered`), or computes an array and runs a plate
# (`nested_late_array`).
@kernel nested_late_entry(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        entry = xs[1]
        scale = counted_log(t)
        root::Float64 = sqrt(scale)
        inner = plate(xs) do xi
            xi * scale + root
        end
        sum(inner) + entry
    end
    total::Float64 = sum(cells)
end

@kernel nested_late_ordered(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        entry = xs[1] < 0.0 ? throw(ArgumentError("negative entry")) : xs[1]
        scale = log(t)
        inner = plate(xs) do xi
            xi * scale
        end
        sum(inner) + entry
    end
    total::Float64 = sum(cells)
end

@kernel nested_late_array(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        shifted = xs .+ t
        squares = plate(shifted) do s
            s^2
        end
        scale = counted_log(t)
        inner = plate(shifted) do s
            s * scale
        end
        sum(inner) + sum(squares)
    end
    total::Float64 = sum(cells)
end

@kernel nested_outer_counted(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        scale = counted_exp(-t)
        inner = plate(xs) do xi
            xi * scale
        end
        sum(inner)
    end
    total::Float64 = sum(cells)
end

@kernel nested_inner_counted(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        inner = plate(xs) do xi
            scale = counted_exp(-t)
            xi * scale
        end
        sum(inner)
    end
    total::Float64 = sum(cells)
end

# The same cells for the source backends, which call `log` itself.
@kernel nested_late_squares(groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        shifted = xs .+ 1.0
        squares = plate(shifted) do s
            s^2
        end
        scale = log(t)
        inner = plate(shifted) do s
            s * scale
        end
        sum(inner) + sum(squares)
    end
    total::Float64 = sum(cells)
end

# Host `prepare_data` counterparts for `jax_source`: the plate reads data ports
# alone, and `theta` scales its sum on the device.
@kernel host_repeated(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = exp(-t)
        yi * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_varying(theta::Float64, y::Vector{Float64}, t::Vector{Float64}) = begin
    cells = plate(y, t) do yi, ti
        scale = exp(-ti)
        yi * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_chained(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, t) do yi, ti
        x = yi + 1.0
        shift = ti + 2.0
        scale = exp(-shift)
        x * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_guarded(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(t)) do yi, t
        scale = t > 0.0 ? exp(-t) : log(-t)
        yi * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_norm_like(theta::Float64, y::Vector{Float64}, mu::Float64, sigma::Float64) = begin
    cells = plate(y) do yi
        z = (yi - mu) / sigma
        -0.5 * z^2 - log(sigma)
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_checked(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = log(t)
        yi * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_selected(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        yi > 0.0 ? yi * log(t) : 0.0
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_ordered(theta::Float64, y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = yi < 0.0 ? throw(ArgumentError("negative row")) : yi
        scale = log(t)
        x * scale
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_nested_outer(theta::Float64, groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        scale = exp(-t)
        inner = plate(xs) do xi
            xi * scale
        end
        sum(inner)
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_nested_inner(theta::Float64, groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        inner = plate(xs) do xi
            scale = exp(-t)
            xi * scale
        end
        sum(inner)
    end
    s = sum(cells)
    total::Float64 = theta * s
end

@kernel host_nested_late_ordered(theta::Float64, groups::Vector{Vector{Float64}}, t::Float64) = begin
    cells = plate(groups) do xs
        entry = xs[1] < 0.0 ? throw(ArgumentError("negative entry")) : xs[1]
        scale = log(t)
        inner = plate(xs) do xi
            xi * scale
        end
        sum(inner) + entry
    end
    s = sum(cells)
    total::Float64 = theta * s
end

# The first cell's own statement reads a tuple of two field types at the
# plate's position, which the host translates once per field.
@kernel host_tuple_late(theta::Float64, js::Vector{Int}, g1::Vector{Int}, g2::Vector{String},
                        t::Float64) = begin
    columns = (g1, g2)
    cells = plate(js) do j
        rows = length(columns[j])
        rows * log(t)
    end
    s = sum(cells)
    total::Float64 = theta * s
end

const LATE_GROUPS = (
    Vector{Float64}[],
    [[0.5]],
    [[-1.0], [2.0]],
    [[1.0, 2.0], [-1.0]],
    [[0.5, -1.0], [2.0], [0.1, 0.2, 0.3]],
)
# A loop ahead of the shared work has no termination proof, so no backend runs
# the first cell's on its own: the shared work stays in the loop, in the first
# cell alone.
@traceable function loop_total(yi, x)
    yi < 0 && throw(ArgumentError("negative row"))
    total = 0.0
    for v in x
        total += yi * v
    end
    total
end
@kernel loop_ahead(y::Vector{Float64}, x::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(x)) do yi, x
        z = loop_total(yi, x)
        scale = log(t)
        z * scale + sqrt(2.0 + scale)
    end
    total::Float64 = sum(cells)
end
@kernel loop_ahead_matrix(y::Matrix{Float64}, x::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(x)) do yi, x
        z = loop_total(yi, x)
        scale = log(t)
        z * scale + sqrt(2.0 + scale)
    end
    total::Float64 = sum(cells)
end
@kernel host_loop_ahead(theta::Float64, y::Vector{Float64}, x::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(x)) do yi, x
        z = loop_total(yi, x)
        scale = log(t)
        z * scale + sqrt(2.0 + scale)
    end
    s = sum(cells)
    total::Float64 = theta * s
end
const LOOP_AHEAD_X = [0.5, 2.0, 0.25]

# Work over a vector that every cell shares. The helper writes into a copy of
# it, and the cells go on reading the vector.
@traceable function total_without_first(x)
    v = copy(x)
    v[1] = 0.0
    total = 0.0
    for e in v
        total += e
    end
    total
end
@kernel shared_vector(y::Vector{Float64}, x::Vector{Float64}) = begin
    doubled = 2.0 .* x
    cells = plate(y, Ref(doubled)) do yi, d
        scale = log(total_without_first(d))
        yi * scale + d[1]
    end
    total::Float64 = sum(cells)
end

# A plate or scan over shared values alone (`logs`): one run of it serves every
# cell. A sum reads it, the cells read its entries with their own values, or a
# statement that may throw comes first.
for (prefix, head, tail) in (("", (), ()), ("host_", (:(theta::Float64),), (:theta,)))
    for (name, body) in (
            (:inner_sum, quote
                logs = plate(x) do xj
                    log(xj)
                end
                yi * sum(logs)
            end),
            (:inner_entries, quote
                logs = plate(x) do xj
                    log(xj)
                end
                scaled = plate(logs, yi) do l, yi
                    l * yi
                end
                sum(scaled)
            end),
            (:inner_ordered, quote
                root = sqrt(yi)
                logs = plate(x) do xj
                    log(xj)
                end
                root * sum(logs)
            end),
            (:inner_scan, quote
                logs = scan(x; init = 0.0) do acc, xj
                    next = 0.5 * acc + log(xj)
                    (next, next)
                end
                scaled = plate(logs, yi) do l, yi
                    l * yi
                end
                sum(scaled)
            end))
        @eval @kernel $(Symbol(prefix, name))($(head...), y::Vector{Float64}, x::Vector{Float64}) = begin
            cells = plate(y, Ref(x)) do yi, x
                $(body.args...)
            end
            s = sum(cells)
            total::Float64 = $(isempty(tail) ? :(s) : :(theta * s))
        end
    end
end
# The same over counted calls, a cell that keeps the shared array, and three
# levels, the innermost over the outer shared values alone.
@traceable keep_logs(logs, yi) = (logs = logs, y = yi)
@kernel counted_inner(y::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(y, Ref(x)) do yi, x
        logs = plate(x) do xj
            counted_log(xj)
        end
        path = scan(logs; init = 0.0) do acc, l
            next = 0.5 * acc + l
            (next, next)
        end
        scaled = plate(logs, path, yi) do l, q, yi
            (l + q) * yi
        end
        sum(scaled)
    end
    total::Float64 = sum(cells)
end
@kernel kept_inner(y::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(y, Ref(x)) do yi, x
        logs = plate(x) do xj
            counted_log(xj)
        end
        keep_logs(logs, yi)
    end
end
@kernel deep_inner(y::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(y, Ref(x)) do yi, x
        rows = plate(x, Ref(x), yi) do xi, x, yi
            logs = plate(x) do xj
                counted_log(xj)
            end
            scaled = plate(logs, xi) do l, xi
                l * xi
            end
            yi * sum(scaled)
        end
        sum(rows)
    end
    total::Float64 = sum(cells)
end
warm_bytes(f::F, y, x) where {F} = (f(y, x); @allocated f(y, x))
const INNER_CASES = (:inner_sum, :inner_entries, :inner_ordered, :inner_scan)
const INNER_X = ([0.5, 2.0, 0.25], [1.0, -2.0, 3.0], Float64[])
# The logarithms the program as written computes for the first cell.
inner_logs(name, y, x) = isempty(y) || name === :inner_ordered && first(y) < 0 ? 0 :
    something(findfirst(<(0), x), length(x) + 1) - 1

# `log(t)` runs once, where a first cell reaches it.
late_logs(groups, t) = Int(!isempty(groups) && first(first(groups)) >= 0 && t >= 0)
late_logs(y::Vector{Float64}, t) = Int(!isempty(y) && first(y) >= 0 && t >= 0)

const ROWS = (Float64[], [0.3], [-3.0, 0.0], [1.0, -3.0], [0.3, 1.5, 2.1], fill(0.25, 257))
const GROUPS = (
    Vector{Float64}[],
    [Float64[]],
    [Float64[], Float64[]],
    [[0.5]],
    [Float64[], [1.0, -0.5], Float64[], [2.0, 3.0]],
)

function ordered_reference(y, t)
    total = 0.0
    for yi in y
        yi < 0.0 && throw(ArgumentError("negative row"))
        total += yi * log(t)
    end
    total
end

function log_prefix_reference(y, mu, sigma)
    total = 0.0
    for yi in y
        ly = log(yi)
        total += -0.5 * ((ly - mu) / sigma)^2 - log(sigma) - ly
    end
    total
end

function norm_like_reference(y, mu, sigma)
    total = 0.0
    for yi in y
        z = (yi - mu) / sigma
        total += -0.5 * z^2 - log(sigma)
    end
    total
end

@testset "Structural pre-backend plate-invariant chokepoint" begin
    @test !(ReactiveKernels._HoistedPlateOp <: ReactiveKernels._AuthoredPlateOp)
    for (spec, tys) in (
        (repeated, (Vector{Float64}, Float64)),
        (chained, (Vector{Float64}, Float64)),
        (guarded, (Vector{Float64}, Float64)),
        (norm_like, (Vector{Float64}, Float64, Float64)),
        (checked, (Vector{Float64}, Float64)),
        (nested_outer, (Vector{Vector{Float64}}, Float64)),
    )
        hp = ReactiveKernels._hoist_plan_plates(prepare(spec; want = :total).plan, tys)
        op = only(r.op for r in hp.recipes if ReactiveKernels._is_authored_plate_op(r.op))
        @test op isa ReactiveKernels._HoistedPlateOp
        @test !isempty(op.split.moved)
        @test isempty(op.split.late_shared)
    end
    let hp = ReactiveKernels._hoist_plan_plates(
            prepare(nested_inner; want = :total).plan, (Vector{Vector{Float64}}, Float64))
        outer = only(r.op for r in hp.recipes if ReactiveKernels._is_authored_plate_op(r.op))
        @test outer isa ReactiveKernels._HoistedPlateOp
        @test isempty(outer.split.moved)
        inner = only(r.op for r in outer.split.row.recipes
                     if ReactiveKernels._is_authored_plate_op(r.op))
        @test inner isa ReactiveKernels._HoistedPlateOp
        @test !isempty(inner.split.moved)
    end
    for (spec, tys) in (
        (varying, (Vector{Float64}, Vector{Float64})),
        (selected, (Vector{Float64}, Float64)),
    )
        hp = ReactiveKernels._hoist_plan_plates(prepare(spec; want = :total).plan, tys)
        op = only(r.op for r in hp.recipes if ReactiveKernels._is_authored_plate_op(r.op))
        @test op isa ReactiveKernels._AuthoredPlateOp
    end
    let op = only(r.op for r in prepare(ordered; want = :total).plan.recipes
                  if r.op isa ReactiveKernels._AuthoredPlateOp)
        sp = ReactiveKernels._split_plate_invariants(
            op.kernel.plan, (nothing, Float64); all_types = (Float64, Float64))
        @test sp !== nothing
        @test isempty(sp.moved)
        @test !isempty(sp.late_shared)
    end
end

@testset "Native hoisting preserves SIMD on pure prefixes and first-cell error order on throwing prefixes" begin
    k_norm = prepare(norm_like; want = :total)
    k_norm([1.0], 0.0, 1.5)
    ast = string(k_norm.ast)
    @test occursin("_plate_simd_cells", ast)
    @test !occursin("plate_first#", ast)
    k_mu = prepare(norm_like_computed_mu; want = :total)
    k_mu([1.0 2.0; 3.0 4.0], [1.0, 2.0], [0.5, -0.25], 1.5)
    ast_mu = string(k_mu.ast)
    @test occursin("_plate_simd_cells", ast_mu)
    @test !occursin("plate_first#", ast_mu)
    k_norm_c = prepare(norm_like_counted; want = :total)
    for y in ROWS, sigma in (-0.5, 1.5)
        if !isempty(y) && sigma < 0
            @test_throws DomainError k_norm(y, 0.25, sigma)
        else
            @test k_norm(y, 0.25, sigma) ≈ norm_like_reference(y, 0.25, sigma)
        end
        if sigma > 0
            NATIVE_CALLS[] = 0
            @test k_norm_c(y, 0.25, sigma) ≈ norm_like_reference(y, 0.25, sigma)
            @test NATIVE_CALLS[] == Int(!isempty(y))
        end
    end
    ad_norm = prepare_ad(k_norm, AutoEnzyme(; mode = Enzyme.Reverse),
                         [0.3, 1.5, 2.1], 0.25, 1.5; active = (:mu, :sigma))
    val, (dmu, dsigma) = ad_value_and_gradient(ad_norm, [0.3, 1.5, 2.1], 0.25, 1.5)
    zs = ([0.3, 1.5, 2.1] .- 0.25) ./ 1.5
    @test val ≈ norm_like_reference([0.3, 1.5, 2.1], 0.25, 1.5)
    @test dmu ≈ sum(zs) / 1.5
    @test dsigma ≈ sum(abs2, zs) / 1.5 - 3 / 1.5

    k_ord = prepare(ordered; want = :total)
    k_ord_c = prepare(ordered_counted; want = :total)
    for y in ROWS, t in (-0.5, 0.2)
        expected = try
            (:ok, ordered_reference(y, t))
        catch e
            (:err, typeof(e))
        end
        actual = try
            (:ok, k_ord(y, t))
        catch e
            (:err, typeof(e))
        end
        @test first(actual) == first(expected)
        if first(expected) === :ok
            @test last(actual) ≈ last(expected)
        else
            @test last(actual) === last(expected)
        end
        if first(expected) === :ok
            NATIVE_CALLS[] = 0
            @test k_ord_c(y, t) ≈ last(expected)
            @test NATIVE_CALLS[] == Int(!isempty(y))
        end
    end
    ad_ord = prepare_ad(k_ord, AutoEnzyme(; mode = Enzyme.Reverse),
                        [0.3, 1.5, 2.1], 0.2; active = (:y, :t))
    for y in (Float64[], [0.3, 1.5, 2.1])
        v, (dy, dt) = ad_value_and_gradient(ad_ord, y, 0.2)
        @test v ≈ sum(y) * log(0.2)
        @test dy ≈ fill(log(0.2), length(y))
        @test dt ≈ sum(y) / 0.2
    end

    k_no = prepare(nested_outer_counted; want = :total)
    k_ni = prepare(nested_inner_counted; want = :total)
    for g in GROUPS
        expected = sum(xs -> sum(xs; init = 0.0) * exp(-0.2), g; init = 0.0)
        NATIVE_CALLS[] = 0
        @test k_no(g, 0.2) ≈ expected
        @test NATIVE_CALLS[] == Int(!isempty(g))
        NATIVE_CALLS[] = 0
        @test k_ni(g, 0.2) ≈ expected
        @test NATIVE_CALLS[] == count(!isempty, g)
    end
end

@testset "A pure per-row statement that may throw keeps the vector loop and first-cell error order" begin
    # Exceptions keep the order of the cells as written (CONTRIBUTING, "Lazy
    # branches"; first-cell order, todo 0oxwj1g), and shared work behind a
    # statement that may only throw leaves the cell loop a vector loop: kept at
    # the first cell inside the loop, it made such a plate's gradient 24 to 32%
    # slower at 5,000 rows (todo 014kjrq).
    k = prepare(log_prefix; want = :total)
    k([1.0], 0.0, 1.5)
    ast = string(k.ast)
    @test occursin("_plate_simd_cells", ast)
    @test !occursin("plate_first#", ast)
    let op = only(r.op for r in k.plan.recipes if r.op isa ReactiveKernels._AuthoredPlateOp)
        sp = ReactiveKernels._split_plate_invariants(
            op.kernel.plan, (nothing, Float64, Float64); all_types = (Float64, Float64, Float64))
        @test !isempty(sp.late_shared)
        @test sp.late_prologue
    end
    raised(f) = try
        (:ok, f())
    catch e
        (:err, e)
    end
    for (y, sigma) in ((Float64[], -0.5), ([2.0], 1.5), ([-1.0, 2.0], -0.5), ([1.0, -2.0], -0.5),
                       ([1.0, -2.0], 0.5), ([0.3, 1.5, 2.1], 0.7), (fill(0.25, 257), 0.7))
        expected = raised(() -> log_prefix_reference(y, 0.25, sigma))
        actual = raised(() -> k(y, 0.25, sigma))
        @test first(actual) === first(expected)
        if first(expected) === :ok
            @test last(actual) ≈ last(expected)
        else
            # Which statement raised: the cell's `log(yi)` or the shared `log(sigma)`.
            @test last(actual) isa DomainError && last(actual).val === last(expected).val
        end
    end
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), [0.3, 1.5, 2.1], 0.25, 0.7;
                    active = (:mu, :sigma))
    for y in (Float64[], [0.3, 1.5, 2.1])
        v, (dmu, dsigma) = ad_value_and_gradient(ad, y, 0.25, 0.7)
        zs = (log.(y) .- 0.25) ./ 0.7
        @test v ≈ log_prefix_reference(y, 0.25, 0.7)
        @test dmu ≈ sum(zs; init = 0.0) / 0.7
        @test dsigma ≈ sum(abs2, zs; init = 0.0) / 0.7 - length(y) / 0.7
    end
    kc = prepare(log_prefix_counted; want = :total)
    kc([1.0], 0.0, 1.5)
    @test occursin("plate_first#", string(kc.ast))
    for y in ROWS
        all(>(0), y) || continue
        NATIVE_CALLS[] = 0
        @test kc(y, 0.25, 0.7) ≈ log_prefix_reference(y, 0.25, 0.7)
        @test NATIVE_CALLS[] == length(y)
    end
end

@testset "An array read ahead of shared work keeps the vector loop and first-cell error order" begin
    k = prepare(lookup_prefix; want = :total)
    alpha = [0.1, -0.4, 0.25]
    y, g = [0.3, -0.2, 0.9, 0.0], [1, 3, 3, 2]
    @test k(y, g, alpha, 0.7) ≈ sum(@. -0.5 * ((y - alpha[g]) / 0.7)^2 - log(0.7))
    ast = string(k.ast)
    @test occursin("_plate_simd_cells", ast)
    @test !occursin("plate_first#", ast)
    @test k(Float64[], Int[], alpha, -0.7) == 0.0
    @test_throws BoundsError k(y, [4, 1, 1, 1], alpha, -0.7)
    @test_throws DomainError k(y, [1, 4, 1, 1], alpha, -0.7)
    @test_throws BoundsError k(y, [1, 4, 1, 1], alpha, 0.7)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), y, g, alpha, 0.7;
                    active = (:alpha, :sigma))
    v, (dalpha, dsigma) = ad_value_and_gradient(ad, y, g, alpha, 0.7)
    z = (y .- alpha[g]) ./ 0.7
    @test v ≈ k(y, g, alpha, 0.7)
    @test dalpha ≈ [sum(z[g .== i]; init = 0.0) / 0.7 for i in 1:3]
    @test dsigma ≈ sum(abs2, z) / 0.7 - length(y) / 0.7
end

@testset "A gathered view of an abstract argument ahead of shared work keeps the vector loop" begin
    # The view's declared type, `SubArray`, gives the row's `sd * zi` no cell
    # type. Its type at the `Vector{Float64}` exemplar does, and with it
    # `log(sigma)` leaves the cell loop instead of staying at the first cell
    # (todo 1fiwb9o: a grouped RKPPL likelihood kept its log scale at the
    # first row this way).
    z, g, y = [0.3, -0.2, 0.9], [1, 3, 2, 3], [0.1, 0.5, -0.3, 0.2]
    k = prepare_nonallocating(gathered_view_prefix, z, g, y, 1.3, 0.7; want = :total)
    reference(g, y, sd, sigma) = sum(@. -0.5 * ((y - sd * z[g]) / sigma)^2 - log(sigma); init = 0.0)
    long_g, long_y = [mod1(7i, 3) for i in 1:257], [0.01i for i in 1:257]
    for (rows_g, rows_y) in ((g, y), (g[1:1], y[1:1]), (long_g, long_y))
        @test k(z, rows_g, rows_y, 1.3, 0.7) ≈ reference(rows_g, rows_y, 1.3, 0.7)
    end
    ast = string(code_expr(k))
    @test occursin("_plate_simd_cells", ast)
    @test !occursin("plate_first#", ast)
    @test_throws DomainError k(z, g, y, 1.3, -0.7)
    @test k(z, Int[], Float64[], 1.3, -0.7) == 0.0
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), z, g, y, 1.3, 0.7;
                    active = (:sd, :sigma))
    for (rows_g, rows_y) in ((g, y), (Int[], Float64[]), (long_g, long_y))
        v, (dsd, dsigma) = ad_value_and_gradient(ad, z, rows_g, rows_y, 1.3, 0.7)
        r = rows_y .- 1.3 .* z[rows_g]
        @test v ≈ reference(rows_g, rows_y, 1.3, 0.7)
        @test dsd ≈ sum(r .* z[rows_g]; init = 0.0) / 0.7^2 atol = 1e-12
        @test dsigma ≈ sum(abs2, r; init = 0.0) / 0.7^3 - length(rows_y) / 0.7 atol = 1e-12
    end
end

@testset "Shared work behind a statement of a cell that holds a plate runs once" begin
    # Work over shared values that every cell repeats is a bug (user guidance
    # `plates_hoist_invariants`, RKPPLBench brief 2agdv2).
    entry_reference(groups, t) = sum(xs -> sum(xs) * log(t) + length(xs) * sqrt(log(t)) + xs[1],
                                     groups; init = 0.0)
    array_reference(groups, t) = sum(xs -> sum(x -> (x + t) * log(t) + (x + t)^2, xs; init = 0.0),
                                     groups; init = 0.0)
    for (spec, reference, data) in (
            (nested_late_entry, entry_reference,
             ([Float64[]][1:0], [[0.5]], [[0.5, -1.0], [2.0], [0.1, 0.2, 0.3]])),
            (nested_late_array, array_reference,
             ([Float64[]][1:0], [Float64[]], [[0.5]], [[0.5, -1.0], Float64[], [0.1, 0.2, 0.3]])))
        k = prepare(spec; want = :total)
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), data[end], 1.7; active = :t)
        for groups in data
            NATIVE_CALLS[] = 0
            @test k(groups, 1.7) ≈ reference(groups, 1.7)
            @test NATIVE_CALLS[] == Int(!isempty(groups))
            v, dt = ad_value_and_gradient(ad, groups, 1.7)
            @test v ≈ reference(groups, 1.7)
            h = 1e-6
            @test dt ≈ (reference(groups, 1.7 + h) - reference(groups, 1.7 - h)) / 2h rtol = 1e-7
        end
        @test k(data[1], -1.7) == 0.0
        @test_throws DomainError k(data[end], -1.7)
    end
    # The first cell raises first, as written, where its own statements are
    # proven free of effects.
    k = prepare(nested_late_ordered; want = :total)
    @test k([[0.5, 1.0], [2.0]], 1.7) ≈ 3.5 * log(1.7) + 2.5
    @test k([Float64[]][1:0], -1.0) == 0.0
    @test_throws ArgumentError k([[-0.5], [2.0]], -1.0)
    @test_throws DomainError k([[0.5], [-2.0]], -1.0)
    @test_throws ArgumentError k([[0.5], [-2.0]], 1.7)
    @test_throws BoundsError k([Float64[]], -1.0)
end

const CPP_LOG_COUNTER = raw"""
#include <cmath>
static int log_calls;
static double counted_log(double x) { ++log_calls; return std::log(x); }
extern "C" int take_log_calls() { int n = log_calls; log_calls = 0; return n; }
"""

@testset "A plate or scan over shared values runs once ahead of the cells" begin
    path_total(x) = (q = 0.0; s = 0.0; for l in log.(x); q = 0.5q + l; s += l + q; end; s)
    y, x = [0.5, 1.0, 2.0], [0.5, 2.0, 0.25]
    # Work shared by every cell of the innermost of three plates leaves that
    # plate alone, so it runs once per cell of the outermost.
    for (k, runs, reference) in (
            (counted_inner, rows -> 1, (y, x) -> sum(y; init = 0.0) * path_total(x)),
            (deep_inner, length, (y, x) -> sum(y; init = 0.0) * sum(x) * sum(log, x)))
        f = prepare(k; want = :total)
        owned = prepare_nonallocating(k, y, x; want = :total)
        for g in (f, owned), rows in (Float64[], [0.3], y, fill(0.25, 257))
            NATIVE_CALLS[] = 0
            @test g(rows, x) ≈ reference(rows, x)
            @test NATIVE_CALLS[] == (isempty(rows) ? 0 : runs(rows) * length(x))
        end
        # A scan over the shared array allocates its own history, once.
        @test warm_bytes(owned, y, x) == warm_bytes(owned, repeat(y, 100), x)
        k === deep_inner && @test warm_bytes(owned, y, x) == 0
        ad = prepare_ad(f, AutoEnzyme(; mode = Enzyme.Reverse), y, x; active = (:y, :x))
        value, (dy, dx) = ad_value_and_gradient(ad, y, x)
        step = 1e-6
        @test value ≈ reference(y, x)
        @test dy ≈ fill(reference([1.0], x), 3)
        @test dx ≈ [(reference(y, x .+ step .* (1:3 .== i)) - reference(y, x .- step .* (1:3 .== i))) / 2step
                    for i in 1:3] rtol = 1e-7
    end
    # A sum of the inner plate streams: no array holds its entries.
    streamed = prepare(inner_sum; want = :total)
    @test warm_bytes(streamed, y, x) == 0
    # The first error is the one the first cell raises as written.
    ordered = prepare(inner_ordered; want = :total)
    raised(f) = try f(); nothing catch e; e end
    @test raised(() -> ordered([-3.0], [1.0, -2.0])).val == -3.0
    @test raised(() -> ordered([3.0, -3.0], [1.0, -2.0])).val == -2.0
    @test raised(() -> ordered([3.0, -3.0], [1.0, 2.0])).val == -3.0
    @test ordered(Float64[], [1.0, -2.0]) == 0.0
    # Cells that keep the array keep it through later calls.
    for g in (prepare(kept_inner; want = :cells), prepare_nonallocating(kept_inner, y, x; want = :cells))
        cells = collect(g(y, x))
        g(y, 10 .* x)
        g(2 .* y, 7 .* x)
        @test all(c.logs == log.(x) for c in cells) && [c.y for c in cells] == y
    end
end

@testset "C++ hoists throwing shared work past pure per-row prefixes" begin
    compiler = Sys.which("c++")
    for runtime in (:exceptions, :portable)
        src = cpp_source(norm_like; name = :norm_like, want = :total, runtime)
        loop_pos = findfirst("for (int64_t rk_plate_index", src)
        @test loop_pos !== nothing
        log_pos = findfirst("rk_cpp::log(", src)
        @test log_pos !== nothing && first(log_pos) < first(loop_pos)
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for C++ norm_like checks"
            continue
        end
        mktempdir() do dir
            source = CPP_LOG_COUNTER * replace(src, "std::log(" => "counted_log(")
            if runtime === :exceptions
                source *= """
                extern "C" int try_norm_like(const double* y, int64_t n, double mu, double sigma, double* out) {
                  try { *out = norm_like(y, n, mu, sigma); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
            end
            file, library = joinpath(dir, "norm.cpp"), joinpath(dir, "norm." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_log_calls)
                f = Libdl.dlsym(handle, runtime === :portable ? :norm_like : :try_norm_like)
                for y in ROWS, sigma in (-0.5, 1.5)
                    out = Ref(-99.0)
                    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ref{Cdouble}),
                                   y, length(y), 0.25, sigma, out)
                    if !isempty(y) && sigma < 0
                        @test status == 4
                    else
                        @test status == 0
                        @test out[] ≈ norm_like_reference(y, 0.25, sigma)
                    end
                    @test ccall(calls, Cint, ()) == Int(!isempty(y) && sigma > 0)
                end
            end
        end
    end
end

@testset "C++ computes shared work once behind a statement that may throw" begin
    compiler = Sys.which("c++")
    native = prepare(log_prefix; want = :total)
    for runtime in (:exceptions, :portable)
        src = cpp_source(log_prefix; name = :log_prefix, want = :total, runtime)
        # `log(sigma)` and the first row's `log(y)` run ahead of the rows.
        body = src[first(findfirst("if (rk_cpp::length(", src)):end]
        loop_pos = first(findfirst("for (int64_t rk_plate_index", body))
        @test count("rk_cpp::log(", body[1:loop_pos]) == 2
        @test !occursin("rk_sigma)", body[loop_pos:end]) ||
            !occursin(r"rk_cpp::log\((rk_context, )?rk_sigma\)", body[loop_pos:end])
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for C++ log_prefix checks"
            continue
        end
        mktempdir() do dir
            source = CPP_LOG_COUNTER * replace(src, "std::log(" => "counted_log(")
            if runtime === :exceptions
                source *= """
                extern "C" int try_log_prefix(const double* y, int64_t n, double mu, double sigma, double* out) {
                  try { *out = log_prefix(y, n, mu, sigma); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
            end
            file, library = joinpath(dir, "log.cpp"), joinpath(dir, "log." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_log_calls)
                f = Libdl.dlsym(handle, runtime === :portable ? :log_prefix : :try_log_prefix)
                for y in ROWS, sigma in (-0.5, 1.5)
                    out = Ref(-99.0)
                    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ref{Cdouble}),
                                   y, length(y), 0.25, sigma, out)
                    expected = try native(y, 0.25, sigma) catch e; e end
                    @test status == (expected isa DomainError ? 4 : 0)
                    expected isa DomainError || @test out[] ≈ expected
                    # The first row's `log(y)`, then `log(sigma)`, then each
                    # row's up to the one that raises.
                    rows = something(findfirst(<(0), y), length(y) + 1) - 1
                    @test ccall(calls, Cint, ()) ==
                        (rows == 0 ? 0 : sigma < 0 ? 1 : 2 + rows)
                end
            end
        end
    end
end

@testset "C++ computes shared work behind a loop in the first cell alone" begin
    compiler = Sys.which("c++")
    for runtime in (:exceptions, :portable), (name, spec, axes) in (
            (:loop_ahead, loop_ahead, 1), (:loop_ahead_matrix, loop_ahead_matrix, 2))
        # The exceptions runtime takes no matrix input.
        axes == 2 && runtime === :exceptions && continue
        native = prepare(spec; want = :total)
        src = cpp_source(spec; name, want = :total, runtime)
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for C++ loop_ahead checks"
            continue
        end
        mktempdir() do dir
            source = CPP_LOG_COUNTER * replace(src, "std::log(" => "counted_log(")
            if runtime === :exceptions
                source *= """
                extern "C" int try_$name(const double* y, int64_t n, const double* x, int64_t k, double t, double* out) {
                  try { *out = $name(y, n, x, k, t); return 0; }
                  catch (const std::domain_error&) { return 4; }
                  catch (const std::invalid_argument&) { return 5; }
                }
                """
            elseif axes == 2
                source *= """
                extern "C" int try_$name(const double* y, int64_t n, int64_t m, const double* x, int64_t k, double t, double* out) {
                  $(name)_inputs in = {{y, n, m}, {x, k}, t};
                  $(name)_outputs result;
                  int status = $name(&in, &result);
                  if (status == 0) *out = result.rk_total;
                  return status;
                }
                """
            end
            file, library = joinpath(dir, "loop.cpp"), joinpath(dir, "loop." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_log_calls)
                f = Libdl.dlsym(handle, runtime === :portable && axes == 1 ? name : Symbol(:try_, name))
                x = LOOP_AHEAD_X
                for row in ROWS, t in (-0.5, 1.7)
                    y = axes == 1 ? row : repeat(row, 1, 3)
                    out = Ref(-99.0)
                    status = axes == 1 ?
                        ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                              y, length(y), x, length(x), t, out) :
                        ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                              y, size(y, 1), size(y, 2), x, length(x), t, out)
                    expected = try native(y, x, t) catch e; e end
                    if expected isa Float64
                        @test status == 0
                        @test out[] ≈ expected
                    else
                        @test status != 0
                        @test (status == 4) == (expected isa DomainError)
                    end
                    @test ccall(calls, Cint, ()) == late_logs(row, t)
                end
            end
        end
    end
end

@testset "C++ computes work over a shared vector once" begin
    compiler = Sys.which("c++")
    native = prepare(shared_vector; want = :total)
    for runtime in (:exceptions, :portable)
        src = cpp_source(shared_vector; name = :shared_vector, want = :total, runtime)
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for C++ shared_vector checks"
            continue
        end
        mktempdir() do dir
            source = CPP_LOG_COUNTER * replace(src, "std::log(" => "counted_log(")
            if runtime === :exceptions
                source *= """
                extern "C" int try_shared_vector(const double* y, int64_t n, const double* x, int64_t k, double* out) {
                  try { *out = shared_vector(y, n, x, k); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
            end
            file, library = joinpath(dir, "vector.cpp"), joinpath(dir, "vector." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_log_calls)
                f = Libdl.dlsym(handle, runtime === :portable ? :shared_vector : :try_shared_vector)
                for y in ROWS, x in ([0.5, 2.0, 0.25], [1.0, -2.0])
                    out = Ref(-99.0)
                    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                   y, length(y), x, length(x), out)
                    expected = try native(y, x) catch e; e end
                    @test status == (expected isa DomainError ? 4 : 0)
                    expected isa DomainError || @test out[] ≈ expected
                    @test ccall(calls, Cint, ()) == Int(!isempty(y) && sum(x[2:end]) > 0)
                end
            end
        end
    end
end

@testset "C++ computes a plate or scan over shared values once" begin
    compiler = Sys.which("c++")
    for runtime in (:exceptions, :portable), name in INNER_CASES
        spec = getfield(@__MODULE__, name)
        native = prepare(spec; want = :total)
        src = cpp_source(spec; name, want = :total, runtime)
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for C++ $name checks"
            continue
        end
        mktempdir() do dir
            source = CPP_LOG_COUNTER * replace(src, "std::log(" => "counted_log(")
            if runtime === :exceptions
                source *= """
                extern "C" int try_$name(const double* y, int64_t n, const double* x, int64_t k, double* out) {
                  try { *out = $name(y, n, x, k); return 0; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
            end
            file, library = joinpath(dir, "inner.cpp"), joinpath(dir, "inner." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_log_calls)
                f = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:try_, name))
                for y in ROWS, x in INNER_X
                    out = Ref(-99.0)
                    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                   y, length(y), x, length(x), out)
                    expected = try native(y, x) catch e; e end
                    @test status == (expected isa DomainError ? 4 : 0)
                    expected isa DomainError || @test out[] ≈ expected
                    @test ccall(calls, Cint, ()) == inner_logs(name, y, x)
                end
            end
        end
    end
end

@testset "JavaScript plate hoisting matches native values, errors, and call counts" begin
    js_cases = (
        (:repeated, repeated, (; y = Vector{Float64}, t = Float64)),
        (:varying, varying, (; y = Vector{Float64}, t = Vector{Float64})),
        (:chained, chained, (; y = Vector{Float64}, t = Float64)),
        (:guarded, guarded, (; y = Vector{Float64}, t = Float64)),
        (:norm_like, norm_like, (; y = Vector{Float64}, mu = Float64, sigma = Float64)),
        (:checked, checked, (; y = Vector{Float64}, t = Float64)),
        (:selected, selected, (; y = Vector{Float64}, t = Float64)),
        (:ordered, ordered, (; y = Vector{Float64}, t = Float64)),
        (:nested_outer, nested_outer, (; groups = Vector{Vector{Float64}}, t = Float64)),
        (:nested_inner, nested_inner, (; groups = Vector{Vector{Float64}}, t = Float64)),
        (:nested_late_ordered, nested_late_ordered, (; groups = Vector{Vector{Float64}}, t = Float64)),
        (:nested_late_squares, nested_late_squares, (; groups = Vector{Vector{Float64}}, t = Float64)),
        (:loop_ahead, loop_ahead, (; y = Vector{Float64}, x = Vector{Float64}, t = Float64)),
        ((name, getfield(@__MODULE__, name), (; y = Vector{Float64}, x = Vector{Float64}))
         for name in INNER_CASES)...,
    )
    emitted = Dict{Symbol,String}()
    for (name, spec, tys) in js_cases
        src = ReactiveKernels.js_source(spec; want = :total, types = tys, name)
        emitted[name] = src
        @test occursin("for (let ", src)
        name === :loop_ahead && @test count("if (i === 0) {", src) == 1
        if name in (:repeated, :chained, :guarded, :norm_like, :checked, :ordered, :nested_outer,
                    :nested_inner, :nested_late_ordered, :nested_late_squares)
            @test occursin("if (n", src)
        end
    end
    node = ReactiveKernelsJS.default_node()
    if node === nothing
        @test_skip "node is needed to execute JavaScript hoisting checks"
    else
        mktempdir() do dir
            for (name, src) in emitted
                instrumented = """
                let _exp_calls = 0, _log_calls = 0;
                function _rk_counted_exp(x) { _exp_calls += 1; return Math.exp(x); }
                function _rk_counted_log(x) { _log_calls += 1; return Math.log(x); }
                export function _take_counts() {
                  const r = { exp: _exp_calls, log: _log_calls };
                  _exp_calls = 0; _log_calls = 0;
                  return r;
                }
                """ * replace(replace(src, "Math.exp(" => "_rk_counted_exp("),
                               "Math.log(" => "_rk_counted_log(")
                write(joinpath(dir, string(name) * ".mjs"), instrumented)
            end
            driver = joinpath(dir, "driver.mjs")
            write(driver, raw"""
            import fs from "node:fs";
            const req = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
            const mods = {};
            for (const name of new Set(req.map(r => r.name))) {
              mods[name] = await import("./" + name + ".mjs");
            }
            const out = [];
            for (const r of req) {
              const m = mods[r.name];
              m._take_counts();
              let ok = true, value = null, error = null;
              try {
                value = m[r.name](...r.args);
              } catch (e) {
                ok = false;
                error = e && e.name ? e.name : String(e);
              }
              const counts = m._take_counts();
              out.push({ ok, value, error, exp: counts.exp, log: counts.log });
            }
            process.stdout.write(JSON.stringify(out));
            """)
            # Build JSON request payloads manually (only numbers, strings, nested arrays).
            jval(x::AbstractFloat) = repr(Float64(x))
            jval(x::AbstractString) = repr(String(x))
            jval(x::AbstractVector) = "[" * join(map(jval, x), ",") * "]"
            requests = String[]
            expectations = Any[]
            for (name, spec, _) in js_cases
                native = prepare(spec; want = :total)
                if name in (:repeated, :chained, :guarded, :checked, :selected, :ordered)
                    for y in ROWS, t in (-0.5, 0.2)
                        push!(requests, "{\"name\":\"" * string(name) * "\",\"args\":[" * jval(y) * "," * jval(t) * "]}")
                        exp_res = try (:ok, native(y, t)) catch e; (:err, string(nameof(typeof(e)))) end
                        exp_c = name in (:repeated, :chained) ? Int(!isempty(y)) :
                                name === :guarded ? Int(t > 0 && !isempty(y)) : 0
                        log_c = name === :guarded ? Int(t <= 0 && !isempty(y)) :
                                name === :checked ? Int(!isempty(y) && t >= 0) :
                                # The first row that takes the branch computes it for all.
                                name === :selected ? Int(any(>(0.0), y) && t >= 0) :
                                name === :ordered ? late_logs(y, t) : 0
                        push!(expectations, (name, exp_res, exp_c, log_c))
                    end
                elseif name === :norm_like
                    for y in ROWS, sigma in (-0.5, 1.5)
                        push!(requests, "{\"name\":\"norm_like\",\"args\":[" * jval(y) * ",0.25," * jval(sigma) * "]}")
                        exp_res = try (:ok, native(y, 0.25, sigma)) catch e; (:err, string(nameof(typeof(e)))) end
                        push!(expectations, (name, exp_res, 0, Int(!isempty(y) && sigma >= 0)))
                    end
                elseif name === :varying
                    for y in ROWS
                        tv = collect(0.01 .* eachindex(y))
                        push!(requests, "{\"name\":\"varying\",\"args\":[" * jval(y) * "," * jval(tv) * "]}")
                        push!(expectations, (name, (:ok, native(y, tv)), length(y), 0))
                    end
                elseif name === :loop_ahead
                    for y in ROWS, t in (-0.5, 1.7)
                        push!(requests, "{\"name\":\"loop_ahead\",\"args\":[" * jval(y) * "," *
                              jval(LOOP_AHEAD_X) * "," * jval(t) * "]}")
                        exp_res = try (:ok, native(y, LOOP_AHEAD_X, t)) catch e; (:err, string(nameof(typeof(e)))) end
                        push!(expectations, (name, exp_res, 0, late_logs(y, t)))
                    end
                elseif name in INNER_CASES
                    for y in ROWS, x in INNER_X
                        push!(requests, "{\"name\":\"$name\",\"args\":[" * jval(y) * "," * jval(x) * "]}")
                        exp_res = try (:ok, native(y, x)) catch e; (:err, string(nameof(typeof(e)))) end
                        push!(expectations, (name, exp_res, 0, inner_logs(name, y, x)))
                    end
                elseif name in (:nested_late_ordered, :nested_late_squares)
                    for g in LATE_GROUPS, t in (-0.5, 1.7)
                        push!(requests, "{\"name\":\"" * string(name) * "\",\"args\":[" * jval(g) * "," * jval(t) * "]}")
                        exp_res = try (:ok, native(g, t)) catch e; (:err, string(nameof(typeof(e)))) end
                        # The squares raise nothing, so `log(t)` runs ahead of them.
                        log_c = name === :nested_late_squares ? Int(!isempty(g) && t >= 0) : late_logs(g, t)
                        push!(expectations, (name, exp_res, 0, log_c))
                    end
                else
                    for g in GROUPS
                        push!(requests, "{\"name\":\"" * string(name) * "\",\"args\":[" * jval(g) * ",0.2]}")
                        exp_c = name === :nested_outer ? Int(!isempty(g)) : count(!isempty, g)
                        push!(expectations, (name, (:ok, native(g, 0.2)), exp_c, 0))
                    end
                end
            end
            req_path = joinpath(dir, "req.json")
            write(req_path, "[" * join(requests, ",") * "]")
            raw_out = read(`$node $driver $req_path`, String)
            # Parse flat JSON array of objects via simple regex over each `{...}` entry.
            entries = [m.match for m in eachmatch(r"\{[^{}]+\}", raw_out)]
            @test length(entries) == length(expectations)
            for (entry, (name, exp_res, exp_c, log_c)) in zip(entries, expectations)
                ok = occursin("\"ok\":true", entry)
                ec = parse(Int, match(r"\"exp\":(\d+)", entry).captures[1])
                lc = parse(Int, match(r"\"log\":(\d+)", entry).captures[1])
                if first(exp_res) === :ok
                    @test ok
                    val = parse(Float64, match(r"\"value\":([^,}]+)", entry).captures[1])
                    @test val ≈ last(exp_res)
                else
                    @test !ok
                    err = match(r"\"error\":\"([^\"]+)\"", entry).captures[1]
                    @test err == last(exp_res)
                end
                @test ec == exp_c
                @test lc == log_c
            end
        end
    end
end

@testset "JAX host prepare_data plate hoisting matches native values, errors, and call counts" begin
    host_cases = (
        (:host_repeated, host_repeated, (:y, :t), true),
        (:host_varying, host_varying, (:y, :t), false),
        (:host_chained, host_chained, (:y, :t), true),
        (:host_guarded, host_guarded, (:y, :t), true),
        (:host_norm_like, host_norm_like, (:y, :mu, :sigma), true),
        (:host_checked, host_checked, (:y, :t), true),
        (:host_selected, host_selected, (:y, :t), false),
        (:host_ordered, host_ordered, (:y, :t), true),
        (:host_nested_outer, host_nested_outer, (:groups, :t), true),
        (:host_nested_inner, host_nested_inner, (:groups, :t), true),
        (:host_nested_late_ordered, host_nested_late_ordered, (:groups, :t), true),
        (:host_tuple_late, host_tuple_late, (:js, :g1, :g2, :t), true),
        (:host_loop_ahead, host_loop_ahead, (:y, :x, :t), false),
        ((Symbol(:host_, name), getfield(@__MODULE__, Symbol(:host_, name)), (:y, :x), true)
         for name in INNER_CASES)...,
    )
    emitted = Dict{Symbol,String}()
    for (name, spec, data, expects_setup) in host_cases
        text = jax_source(spec; want = :total, data).text
        emitted[name] = text
        @test occursin("def plate_setup(", text) == expects_setup
        name === :host_loop_ahead && @test count("if scale is None:", text) == 1
    end
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON is needed to execute JAX host prepare_data hoisting checks"
    else
        mktempdir() do dir
            for (name, text) in emitted
                write(joinpath(dir, string(name) * ".py"), text)
            end
            driver = joinpath(dir, "driver.py")
            write(driver, raw"""
            import importlib.util, json, sys
            import numpy as np

            class CountedNP:
                def __init__(self):
                    self.exp_calls = 0
                    self.log_calls = 0
                def reset(self):
                    r = (self.exp_calls, self.log_calls)
                    self.exp_calls = 0
                    self.log_calls = 0
                    return r
                def exp(self, x):
                    self.exp_calls += 1
                    return np.exp(x)
                def log(self, x):
                    self.log_calls += 1
                    return np.log(x)
                def __getattr__(self, name):
                    return getattr(np, name)

            with open(sys.argv[1]) as f:
                req = json.load(f)
            mods = {}
            counter = CountedNP()
            for r in req:
                name = r["name"]
                if name not in mods:
                    spec = importlib.util.spec_from_file_location(name, sys.argv[2] + "/" + name + ".py")
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    mod.np = counter
                    mods[name] = mod
            out = []
            for r in req:
                mod = mods[r["name"]]
                counter.reset()
                ok, value, error = True, None, None
                try:
                    prep = mod.prepare_data(**r["kwargs"])
                    value = float(prep["s"])
                except Exception as e:
                    ok = False
                    error = str(e)
                ec, lc = counter.reset()
                out.append({"ok": ok, "value": value, "error": error, "exp": ec, "log": lc})
            sys.stdout.write(json.dumps(out))
            """)
            jval(x::AbstractFloat) = repr(Float64(x))
            jval(x::AbstractVector) = "[" * join(map(jval, x), ",") * "]"
            requests = String[]
            expectations = Any[]
            for (name, spec, _, _) in host_cases
                native = prepare(spec; want = :total)
                if name in (:host_repeated, :host_chained, :host_guarded, :host_checked, :host_selected, :host_ordered)
                    for y in ROWS, t in (-0.5, 0.2)
                        push!(requests, "{\"name\":\"" * string(name) * "\",\"kwargs\":{\"y\":" * jval(y) * ",\"t\":" * jval(t) * "}}")
                        exp_res = try
                            (:ok, native(1.0, y, t))
                        catch e
                            (:err, e isa ArgumentError ? e.msg : "DomainError")
                        end
                        exp_c = name in (:host_repeated, :host_chained) ? Int(!isempty(y)) :
                                name === :host_guarded ? Int(t > 0 && !isempty(y)) : 0
                        log_c = name === :host_guarded ? Int(t <= 0 && !isempty(y)) :
                                name === :host_checked ? Int(!isempty(y) && t >= 0) :
                                name === :host_selected ? count(>(0.0), y) * Int(t >= 0) :
                                name === :host_ordered ? late_logs(y, t) : 0
                        push!(expectations, (name, exp_res, exp_c, log_c))
                    end
                elseif name === :host_norm_like
                    for y in ROWS, sigma in (-0.5, 1.5)
                        push!(requests, "{\"name\":\"host_norm_like\",\"kwargs\":{\"y\":" * jval(y) * ",\"mu\":0.25,\"sigma\":" * jval(sigma) * "}}")
                        exp_res = try (:ok, native(1.0, y, 0.25, sigma)) catch; (:err, "DomainError") end
                        push!(expectations, (name, exp_res, 0, Int(!isempty(y) && sigma >= 0)))
                    end
                elseif name === :host_varying
                    for y in ROWS
                        tv = collect(0.01 .* eachindex(y))
                        push!(requests, "{\"name\":\"host_varying\",\"kwargs\":{\"y\":" * jval(y) * ",\"t\":" * jval(tv) * "}}")
                        push!(expectations, (name, (:ok, native(1.0, y, tv)), length(y), 0))
                    end
                elseif name === :host_loop_ahead
                    for y in ROWS, t in (-0.5, 1.7)
                        push!(requests, "{\"name\":\"host_loop_ahead\",\"kwargs\":{\"y\":" * jval(y) *
                              ",\"x\":" * jval(LOOP_AHEAD_X) * ",\"t\":" * jval(t) * "}}")
                        exp_res = try
                            (:ok, native(1.0, y, LOOP_AHEAD_X, t))
                        catch e
                            (:err, e isa ArgumentError ? e.msg : "DomainError")
                        end
                        push!(expectations, (name, exp_res, 0, late_logs(y, t)))
                    end
                elseif Symbol(chopprefix(string(name), "host_")) in INNER_CASES
                    for y in ROWS, x in INNER_X
                        push!(requests, "{\"name\":\"$name\",\"kwargs\":{\"y\":" * jval(y) * ",\"x\":" * jval(x) * "}}")
                        exp_res = try (:ok, native(1.0, y, x)) catch; (:err, "DomainError") end
                        push!(expectations, (name, exp_res, 0,
                            inner_logs(Symbol(chopprefix(string(name), "host_")), y, x)))
                    end
                elseif name === :host_nested_late_ordered
                    for g in LATE_GROUPS, t in (-0.5, 1.7)
                        push!(requests, "{\"name\":\"host_nested_late_ordered\",\"kwargs\":{\"groups\":" * jval(g) * ",\"t\":" * jval(t) * "}}")
                        exp_res = try
                            (:ok, native(1.0, g, t))
                        catch e
                            (:err, e isa ArgumentError ? e.msg : "DomainError")
                        end
                        push!(expectations, (name, exp_res, 0, late_logs(g, t)))
                    end
                elseif name === :host_tuple_late
                    for js in ([1, 2, 1], [2], [3, 1], [1, 3]), t in (-0.5, 1.7)
                        push!(requests, "{\"name\":\"host_tuple_late\",\"kwargs\":{\"js\":[" * join(js, ",") *
                              "],\"g1\":[4,5,6],\"g2\":[\"a\",\"b\"],\"t\":" * jval(t) * "}}")
                        exp_res = try
                            (:ok, native(1.0, js, [4, 5, 6], ["a", "b"], t))
                        catch e
                            (:err, string(nameof(typeof(e))))
                        end
                        push!(expectations, (name, exp_res, 0, Int(first(js) <= 2 && t >= 0)))
                    end
                else
                    for g in GROUPS
                        push!(requests, "{\"name\":\"" * string(name) * "\",\"kwargs\":{\"groups\":" * jval(g) * ",\"t\":0.2}}")
                        exp_c = name === :host_nested_outer ? Int(!isempty(g)) : count(!isempty, g)
                        push!(expectations, (name, (:ok, native(1.0, g, 0.2)), exp_c, 0))
                    end
                end
            end
            req_path = joinpath(dir, "req.json")
            write(req_path, "[" * join(requests, ",") * "]")
            raw_out = read(`$RK_JAX_PYTHON $driver $req_path $dir`, String)
            entries = [m.match for m in eachmatch(r"\{[^{}]+\}", raw_out)]
            @test length(entries) == length(expectations)
            for (entry, (name, exp_res, exp_c, log_c)) in zip(entries, expectations)
                ok = occursin("\"ok\": true", entry)
                ec = parse(Int, match(r"\"exp\": (\d+)", entry).captures[1])
                lc = parse(Int, match(r"\"log\": (\d+)", entry).captures[1])
                if first(exp_res) === :ok
                    @test ok
                    val = parse(Float64, match(r"\"value\": ([^,}]+)", entry).captures[1])
                    @test val ≈ last(exp_res)
                else
                    @test !ok
                    @test occursin(last(exp_res), entry)
                end
                @test ec == exp_c
                @test lc == log_c
            end
        end
    end
end


# `log(level)` is `yi` after the stable rewrites, which read `level`'s definition
# across the statements, and `Inf` as written at 800.
@kernel rewritten_prefix(y::Vector{Float64}, alpha::Vector{Float64}, sigma::Float64) = begin
    cells = plate(y, Ref(alpha)) do yi, a
        level = exp(yi)
        k = round(Int, log(level))
        mu = a[k]
        mu - log(sigma)
    end
    total::Float64 = sum(cells)
end

@testset "The first cell ahead of shared work is rewritten as the cells are" begin
    alpha = collect(1.0:900.0)
    k = prepare(rewritten_prefix; want = :total)
    @test k([800.0, 3.0], alpha, 1.0) == 803.0
    @test_throws BoundsError k([1000.0, 3.0], alpha, -1.0)
end

# Declared shared work of a cell that holds a plate converts as written, whether
# it is the cell's first statement or stands behind one that may throw.
@kernel nested_declared(groups::Vector{Vector{Float64}}, n::Vector{Int}) = begin
    cells = plate(groups) do xs
        s::Float64 = sum(n)
        inner = plate(xs) do x
            x + (s isa Float64 ? 0.0 : 1000.0)
        end
        sum(inner)
    end
    total::Float64 = sum(cells)
end
@kernel nested_late_declared(groups::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    cells = plate(groups) do xs
        start = xs[1]
        s::Int = sum(w)
        inner = plate(xs) do x
            x + s
        end
        sum(inner) + start
    end
    total::Float64 = sum(cells)
end

# The cell's argument check comes first in it. Over untyped groups nothing
# proves the check, so the shared work stays behind it.
@kernel checked_cell(xs::Vector{Float64}, t::Float64) = begin
    entry = first(xs)
    scale = log(t)
    inner = plate(xs) do xi
        xi * scale
    end
    out = sum(inner) + entry
end
@kernel nested_checked(groups::Vector{Any}, t::Float64) = begin
    cells = plate(groups) do g
        r = checked_cell(g, t)
        r
    end
    total = sum(cells)
end

@testset "Shared work stays behind a cell's unproven argument check" begin
    # Untyped groups dispatch at run time, which `prepare` warns about.
    k = @test_logs (:warn,) match_mode = :any prepare(nested_checked; want = :total)
    @test k(Any[[1.0, 2.0]], 2.0) ≈ 3.0 * log(2.0) + 1.0
    @test_throws DomainError k(Any[[1.0, 2.0]], -1.0)
    @test_throws MethodError k(Any[Float32[1, 2]], 2.0)
    @test_throws MethodError k(Any[Float32[1, 2]], -1.0)
end

@testset "Declared shared work of a cell that holds a plate is converted" begin
    groups = [[1.0, 2.0], [3.0]]
    @test prepare(nested_declared; want = :total)(groups, [1, 2]) == 6.0
    k = prepare(nested_late_declared; want = :total)
    @test k(groups, [1.0, 1.0]) == 16.0
    @test_throws InexactError k(groups, [1.0, 0.5])
end

end
