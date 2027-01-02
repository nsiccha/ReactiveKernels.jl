module BranchPartition

using ReactiveKernels

# Instrumentation counts arm evaluations (a semantic control for laziness).
const arm_calls = Ref(0)
counted_log(x) = (arm_calls[] += 1; log(x))

@kernel arithmetic(x::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(x, y) do xi, yi
        yi > 0 ? xi * yi : 2.0 * xi + 1.0
    end
    total = sum(cells)
end

@kernel fixed_arm(x::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(x, y) do xi, yi
        yi > 0 ? xi * counted_log(yi) : 2.0 * xi + 1.0
    end
    return cells
end

@kernel flagged(x::Vector{Float64}, flag::Vector{Bool}) = begin
    cells = plate(x, flag) do xi, fi
        fi ? xi * xi : -xi
    end
    return cells
end

# The `log` arm is invalid (DomainError) on the lanes it does not take.
@kernel guarded(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? counted_log(xi * yi) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# The same cell over a live predictor without a declared type, and over one
# whose rank is unknown.
@kernel guarded_predictor(a::Float64, b::Float64, c::Vector{Float64},
                          y::Vector{Float64}) = begin
    mu = a .+ b .* c
    pointwise = plate(mu, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi * yi) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel guarded_any(x, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi * yi) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# A bound condition that throws for a negative value.
@kernel throwing_lane_condition(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = sqrt(yi) > 1 ? 2xi : xi
        cell
    end
    total::Float64 = sum(pointwise)
end

# The comparison reads a bound column and a number written in the cell.
# Keep the number in the selected arm too. Negative z is valid on the other arm.
@kernel written_cutoff(x::Vector{Float64}, y::Vector{Int}) = begin
    pointwise = plate(x, y) do z, i
        limit = 2
        cell::Float64 = i <= limit ? log(z) + limit : -z
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel shared_cutoff(x::Vector{Float64}, y::Vector{Float64}, chosen::Bool) = begin
    cs = plate(x, y, chosen) do a, b, yes
        limit = 2.0
        value::Float64 = yes ? a + b : limit
        value
    end
    total::Float64 = sum(cs)
end

@kernel typed_cutoff(x::Vector{Float64}, y::Vector{Int}) = begin
    cs = plate(x, y) do a, b
        limit::Float64 = 2
        value::Float64 = b <= limit && limit isa Float64 ? a : -a
        value
    end
    total::Float64 = sum(cs)
end

const cutoff_calls = Ref(0)
const cutoff_flip = Ref(false)
function changing_cutoff(i, limit)
    cutoff_calls[] += 1
    xor(i <= limit, cutoff_flip[])
end
@kernel observed_cutoff(x::Vector{Float64}, y::Vector{Int}) = begin
    cs = plate(x, y) do z, i
        limit = 2
        value::Float64 = changing_cutoff(i, limit) ? z : -z
        value
    end
    return cs
end

# Conditions that read written numbers alone, as a law that checks its own
# parameters has where the model writes them. `counted_log` stands for the
# law's normalizer: work over the fixed parameters `v`, behind the check.
@kernel written_scale(x::Vector{Float64}, v::Float64) = begin
    cs = plate(x, v) do xi, vi
        scale = 1.5
        value::Float64 = scale > 0 ? counted_log(vi) - abs2(xi / scale) : -Inf
        value
    end
    total::Float64 = sum(cs)
end

@kernel written_bad_scale(x::Vector{Float64}, v::Float64) = begin
    cs = plate(x, v) do xi, vi
        scale = -1.5
        value::Float64 = scale > 0 ? counted_log(vi) - abs2(xi / scale) : -xi
        value
    end
    total::Float64 = sum(cs)
end

# Every parameter of the normalizer is written, and the live `m` is shared.
@kernel written_law(x::Vector{Float64}, m::Float64) = begin
    cs = plate(x, m) do xi, mi
        shape = 2.5
        scale = 1.5
        value::Float64 = scale > 0 ? counted_log(shape) - abs2((xi - mi) / scale) : -Inf
        value
    end
    total::Float64 = sum(cs)
end

# A test whose outcome a later definition or a state could change.
@kernel written_observed(x::Vector{Float64}, v::Float64) = begin
    cs = plate(x, v) do xi, vi
        scale = 1.5
        value::Float64 = changing_cutoff(scale, 2) ? counted_log(vi) + xi : -xi
        value
    end
    total::Float64 = sum(cs)
end

@kernel throwing_cutoff(x::Vector{Float64}, y::Vector{Int}) = begin
    cs = plate(x, y) do z, i
        limit = 2
        value::Float64 = sqrt(i) <= limit ? log(z) : -z
        value
    end
    return cs
end

@kernel two_domains(x::Vector{Float64}, y::Vector{Int}) = begin
    cs = plate(x, y) do z, i
        limit = 2
        value::Float64 = i <= limit ? log(z) : sqrt(z)
        value
    end
    return cs
end

# The counted `log` in the arm reads only the shared number `s`; it is the same
# on every lane that takes the arm.
@kernel guarded_counted_shared(x::Vector{Float64}, y::Vector{Float64}, s::Float64) = begin
    pointwise = plate(x, y, s) do xi, yi, si
        cell::Float64 = yi > 0 ? xi * counted_log(si) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# Natural indexed arguments also remain borrowed when a bound guard partitions
# their lanes. The same cell is used with direct, packed and matrix storage.
@kernel gathered_guard(values, groups::Vector{Int}, flags::Vector{Bool}) = begin
    xs = ReactiveKernels._readonly_gather(values, groups)
    pointwise = plate(xs, flags) do x, flag
        cell::Float64 = flag ? log(x) : -x
        cell
    end
    total::Float64 = sum(pointwise)
    return total
end

@kernel packed_gathered_guard(values::Vector{Float64}, groups::Vector{Int},
                              flags::Vector{Bool}) = begin
    block = view(values, 2:(length(values) - 1))
    return gathered_guard(block, groups, flags)
end

@kernel matrix_gathered_guard(values::Matrix{Float64}, groups::Vector{Int},
                              flags::Vector{Bool}) = begin
    block = view(values, :, 2)
    return gathered_guard(block, groups, flags)
end

# A guarded total composed into a caller: the child's plate port is scoped
# under the caller's `t` (`t.pointwise`), while its sum keeps the source
# `sum(pointwise)`.
@kernel guarded_total(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi * yi) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
    return total
end

@kernel guarded_caller(x::Vector{Float64}, y::Vector{Float64}) = begin
    t = guarded_total(x, y)
    return 3.0 * t
end

# Three arms by level; the interior arm gathers `c[l]`/`c[l-1]`, which are out
# of bounds on the first and last levels, and the nested condition is itself
# never evaluated on first-level lanes.
# (`nlev` is bound data; a condition reading a live input's shape, such as
# `length(c)`, is not bound data and would stay a lazy branch.)
@kernel leveled(eta::Vector{Float64}, level::Vector{Int}, cuts::Vector{Float64},
                w::Vector{Float64}, nlev::Int) = begin
    pointwise = plate(level, eta, w, nlev) do l, e, wi, k
        arm::Float64 = l == 1 ? cuts[1] - e :
            (l == k ? e - cuts[k - 1] : cuts[l] * e - cuts[l - 1])
        wi * arm
    end
    total::Float64 = sum(pointwise)
end

# A live lane vector beside a shared live scalar: each arm gathers `x` at run
# time, while a gradient may hold `x` inactive and `s` active.
@kernel guarded_shared(x::Vector{Float64}, y::Vector{Float64}, s::Float64) = begin
    pointwise = plate(x, y, s) do xi, yi, si
        cell::Float64 = yi > 0 ? xi * log(si) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# Two split plates in sequence. An additional consumer keeps the first plate's
# pointwise boundary so its arms must be reassembled before the second splits.
# The `sqrt` arm is invalid off its lanes.
@kernel chained_arms(mu::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64},
                     obs::Vector{Bool}) = begin
    loc = plate(mu, x, obs) do mi, xi, oi
        l::Float64 = oi ? mi + sqrt(xi) : 0.0
        l
    end
    pointwise = plate(loc, y, obs) do li, yi, oi
        c::Float64 = oi ? -0.5 * (yi - li)^2 : 0.0
        c
    end
    extra::Float64 = sum(loc)
    total::Float64 = sum(pointwise) + 0.0 * extra
end

# A bound lookup in the arm of a live branch, invalid on the lanes a bound
# condition excludes: that condition is nested in the arm, shares its `&&` with
# the live one, guards a lookup every lane shares, or stands inside a composed
# kernel. In `live_lookup` nothing bound excludes the invalid lane.
@kernel excluded_lookup(x::Vector{Float64}, y::Vector{Int}, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, Ref(cuts)) do xi, yi, c
        cell::Float64 = xi > 0 ? (yi < 1 ? 0.0 : c[yi] * xi) : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel conjunct_lookup(x::Vector{Float64}, y::Vector{Int}, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, Ref(cuts)) do xi, yi, c
        cell::Float64 = xi > 0 && yi >= 1 ? c[yi] * xi : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel shared_lookup(x::Vector{Float64}, y::Vector{Int}, n::Int, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, n, Ref(cuts)) do xi, yi, m, c
        cell::Float64 = xi > 0 ? (yi < 1 ? 0.0 : c[m] * xi) : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel width_term(x::Float64, y::Int, cuts::Vector{Float64}) = begin
    low::Float64 = cuts[y]
    value::Float64 = low >= cuts[y + 1] ? -Inf : log(cuts[y + 1] - low) * x
end
@kernel composed_lookup(x::Vector{Float64}, y::Vector{Int}, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, Ref(cuts)) do xi, yi, c
        cell::Float64 = xi > 0 ? (yi < 1 ? xi : width_term(xi, yi, c)) : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
@kernel live_lookup(x::Vector{Float64}, y::Vector{Int}, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, Ref(cuts)) do xi, yi, c
        cell::Float64 = xi > 0 ? c[yi] * xi : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
# The condition binds a name of its own, so its bound part is not read alone.
@kernel named_lookup(x::Vector{Float64}, y::Vector{Int}, cuts::Vector{Float64}) = begin
    pointwise = plate(x, y, Ref(cuts)) do xi, yi, c
        cell::Float64 = (xi > 0 && (code = yi; code >= 1)) ? c[yi] * xi : xi
        cell
    end
    total::Float64 = sum(pointwise)
end
# Without a plate, and in the cells of a nested plate, where a value must also
# be finite to be cached.
@kernel scalar_lookup(x::Float64, n::Int, cuts::Vector{Float64}) = begin
    total::Float64 = x > 0 ? (n < 1 ? 0.0 : cuts[n] * x) : x
end
@kernel lookup_rows(y::Vector{Int}, cuts::Vector{Float64}, x::Float64) = begin
    cells = plate(y, Ref(cuts), x) do yi, c, xi
        cell::Float64 = xi > 0 ? (yi < 1 ? xi : c[yi] * xi) : xi
        cell
    end
    total::Float64 = sum(cells)
end
@kernel nested_lookup(ys::Vector{Vector{Int}}, cuts::Vector{Vector{Float64}}, x::Float64) = begin
    terms = plate(ys, cuts, x) do y, c, xi
        lookup_rows(y, c, xi)
    end
    total::Float64 = sum(terms)
end
@kernel log_rows(y::Vector{Float64}, x::Float64) = begin
    cells = plate(y, x) do yi, xi
        cell::Float64 = xi > 0 ? (yi == 0 ? xi : log(yi) * xi) : xi
        cell
    end
    total::Float64 = sum(cells)
end
@kernel nested_logs(ys::Vector{Vector{Float64}}, x::Float64) = begin
    terms = plate(ys, x) do y, xi
        log_rows(y, xi)
    end
    total::Float64 = sum(terms)
end

# Three sibling branches the lanes decide, each with a counted `log` arm that
# is invalid (DomainError) on the lanes that do not take it.
@kernel sibling_guards(x::Vector{Float64}, a::Vector{Float64}, b::Vector{Float64},
                       c::Vector{Float64}) = begin
    pointwise = plate(x, a, b, c) do xi, ai, bi, ci
        p = ai > 0 ? counted_log(xi) : xi - 1.0
        q = bi > 0 ? 2.0 * xi : counted_log(-xi)
        r = ci > 0 ? counted_log(xi * xi) : 0.0
        cell::Float64 = p + q + r
        cell
    end
    total::Float64 = sum(pointwise)
end

# Twelve sibling branches the lanes decide, one flag column each: every arm
# combination as its own plate would be 4096 plates.
let flags = [Symbol(:f, j) for j in 1:12], lanes = [Symbol(:g, j) for j in 1:12]
    terms = [:($(Symbol(:t, j)) = $(lanes[j]) > 0 ? log1p(xi * xi + $j) : $j * xi)
             for j in 1:12]
    @eval @kernel twelve_siblings(x::Vector{Float64},
            $([:($f::Vector{Float64}) for f in flags]...)) = begin
        pointwise = plate(x, $(flags...)) do xi, $(lanes...)
            $(terms...)
            cell::Float64 = +($([Symbol(:t, j) for j in 1:12]...))
            cell
        end
        total::Float64 = sum(pointwise)
    end
end

# A guarded location over a bound index domain, read from captured live
# scalars, with a constant fallback arm, then gathered by a guarded density
# plate. Its extra consumer preserves the intermediate boundary. The `sqrt`
# arm is invalid off its lanes.
@kernel guarded_location(u::Vector{Float64}, x::Vector{Float64},
                         y::Vector{Float64}, idx::Vector{Int},
                         obs::Vector{Bool}) = begin
    a::Float64 = u[1]
    b::Float64 = u[2]
    loc = plate(idx, obs) do i, oi
        if oi
            mi = a + b * sqrt(x[i])
            mi
        else
            0.0
        end
    end
    pointwise = plate(y, loc, obs) do yi, li, oi
        oi ? -0.5 * (yi - li)^2 : 0.0
    end
    extra::Float64 = sum(loc)
    total::Float64 = sum(pointwise) + 0.0 * extra
end

# A bound-only condition computed in the cell first (a cached frontier).
@kernel derived_condition(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        valid::Bool = yi >= 1.0
        cell::Float64 = valid ? counted_log(xi) * yi : 2xi
        cell
    end
    total::Float64 = sum(pointwise)
end

# A constant fallback arm reads no lane argument; split off, it must still
# contribute once per lane.
@kernel constant_fallback(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? xi * yi : 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# A condition on a live value is never partitioned: it stays a lazy branch.
@kernel live_condition(x::Vector{Float64}, s::Float64) = begin
    pointwise = plate(x, s) do xi, si
        cell::Float64 = xi > si ? xi - si : si - xi
        cell
    end
    total::Float64 = sum(pointwise)
end

# A compact Normal-shaped object for constructed endpoints under branch arms.
@kernel endpoint_standard_normal() = begin
    logpdf(z::Float64)::Float64 = -0.5 * log(2π) - 0.5z^2
end

@kernel endpoint_location_scale(standard, location::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = exp(log_scale)
    standardized(x::Float64)::Float64 = (x - location) / scale
    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.logpdf(z) - log_scale
    end
end

@kernel endpoint_normal = endpoint_location_scale(endpoint_standard_normal)

# A constructed endpoint inside a ternary arm (a missingness guard): each
# taken arm carries its own endpoint evaluation after the split.
@kernel guarded_endpoint(y_full::Vector{Float64}, lp::Vector{Float64},
                         mis_pos::Vector{Int}) = begin
    pointwise = plate(y_full, lp, mis_pos) do yf, lpi, mp
        cell::Float64 = mp == 0 ? endpoint_normal(lpi, 1.5).logpdf(yf) : 0.0 * yf
        cell
    end
    total::Float64 = sum(pointwise)
end

# The same object with a counted `log`, under a support guard as a likelihood
# emits it: the arm's graph holds `log_scale`, which reads the scale alone, while
# its closure would run it on every lane.
@kernel counted_location_scale(standard, location::Float64, scale::Float64) = begin
    log_scale::Float64 = counted_log(scale)
    standardized(x::Float64)::Float64 = (x - location) / scale
    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.logpdf(z) - log_scale
    end
end

@kernel counted_normal = counted_location_scale(endpoint_standard_normal)

@kernel guarded_scale(y::Vector{Float64}, m::Float64, s::Float64) = begin
    pointwise = plate(y, m, s) do yi, mi, si
        cell::Float64 = si > 0 ? counted_normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total::Float64 = sum(pointwise)
end

# A condition over a bound number whose evaluation can throw.
@kernel throwing_condition(y::Vector{Float64}, m::Float64, s::Float64) = begin
    pointwise = plate(y, m, s) do yi, mi, si
        cell::Float64 = log(si) > 0 ? mi * yi : yi
        cell
    end
    total::Float64 = sum(pointwise)
end

# The scale's port undeclared, as a plate reading any bound number has it.
@kernel guarded_scale_undeclared(y::Vector{Float64}, m::Float64, s) = begin
    pointwise = plate(y, m, s) do yi, mi, si
        cell::Float64 = si > 0 ? counted_normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total::Float64 = sum(pointwise)
end

# One scale per lane: the guard splits the lanes, and each valid lane's `log`
# is its own value.
@kernel guarded_lane_scale(y::Vector{Float64}, m::Float64, s::Vector{Float64}) = begin
    pointwise = plate(y, m, s) do yi, mi, si
        cell::Float64 = si > 0 ? counted_normal(mi, si).logpdf(yi) : -Inf
        cell
    end
    total::Float64 = sum(pointwise)
end

# A per-lane missingness guard beside a shared scale: two arm plates, and the
# scale's `log` belongs to the one arm that reads it.
@kernel missing_guard_scale(y::Vector{Float64}, m::Float64, s::Float64,
                            g::Vector{Int}) = begin
    pointwise = plate(y, m, s, g) do yi, mi, si, gi
        cell::Float64 = gi == 0 ? counted_normal(mi, si).logpdf(yi) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# A written scale: `counted_log` over the literal is a package call the compiler
# does not fold, while `guarded_endpoint`'s Base `log` over its literal does.
@kernel guarded_written_scale(y::Vector{Float64}, m::Float64, g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yi, mi, gi
        cell::Float64 = gi == 0 ? counted_normal(mi, 1.5).logpdf(yi) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# The endpoint is invalid off-arm (`log` of a nonpositive scale): it must
# never evaluate on lanes that do not take its arm, bound or not.
@kernel lazy_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                          g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = gf == 0 ? endpoint_normal(0.0, yf).logpdf(mf) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# A value-combining call around an in-arm endpoint stays lazy too: no
# eager temporary is hoisted above the branch for it.
@kernel nested_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                            g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = gf == 0 ? 2 * endpoint_normal(0.0, yf).logpdf(mf) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel else_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                          g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = gf == 0 ? 0.0 : endpoint_normal(mf, 1.5).logpdf(yf)
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel named_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                           s::Vector{Float64}, g::Vector{Int}) = begin
    pointwise = plate(y, m, s, g) do yf, mf, sf, gf
        cell::Float64 = gf == 0 ?
            endpoint_normal(; location = mf, scale = sf).logpdf(yf) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel computed_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                              g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = gf == 0 ?
            endpoint_normal(mf + 0.25, exp(mf)).logpdf(log(abs(yf) + 1)) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel and_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                         g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = (gf == 0 && yf > 0) ?
            endpoint_normal(mf, 1.5).logpdf(yf) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# An endpoint in the branch condition (a strict position) keeps the
# established splice path.
@kernel condition_endpoint(y::Vector{Float64}, m::Vector{Float64}) = begin
    pointwise = plate(y, m) do yf, mf
        cell::Float64 = endpoint_normal(mf, 1.5).logpdf(yf) > -2.0 ? 1.0 : -1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

@kernel toplevel_endpoint_arm(y::Float64, m::Float64, g::Int) = begin
    out::Float64 = g == 0 ? endpoint_normal(m, 1.5).logpdf(y) : 0.0 * y
    return out
end

# An endpoint retains its module-private helper inside a lazy branch arm.
nonbase_endpoint_helper(x) = 2x

@kernel helper_standard_normal() = begin
    logpdf(z::Float64)::Float64 = nonbase_endpoint_helper(z) - 0.5 * log(2π)
end

@kernel helper_normal =
    endpoint_location_scale(helper_standard_normal)

@kernel bare_helper() = begin
    value(x::Float64)::Float64 = nonbase_endpoint_helper(x)
end

@kernel bare_helper_branch(x::Vector{Float64}, flag::Vector{Int}) = begin
    pointwise = plate(x, flag) do xi, fi
        cell::Float64 = fi == 0 ? bare_helper.value(xi) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end

end

module EndpointBranchCaller
using ReactiveKernels
using ..BranchPartition
nonbase_endpoint_helper(x) = error("endpoint helper rebound into caller")
@kernel scoped_endpoint_arm(y::Vector{Float64}, m::Vector{Float64},
                            g::Vector{Int}) = begin
    pointwise = plate(y, m, g) do yf, mf, gf
        cell::Float64 = gf == 0 ?
            BranchPartition.helper_normal(mf, 1.5).logpdf(yf) : 0.0
        cell
    end
    total::Float64 = sum(pointwise)
end
end
