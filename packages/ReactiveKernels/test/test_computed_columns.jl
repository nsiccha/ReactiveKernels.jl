# An integer product in a bound column has to wrap in Julia's promoted type
# before it meets a floating-point parameter. Converting the literal 4 to
# 4.0 first reversed the sign of a column, including its reverse derivative.
module IntegerProductTests
using ReactiveKernels, Test
using ReactiveKernels: prepare, prepare_ad, ad_value_and_gradient
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
using DifferentiationInterface: AutoEnzyme
import Enzyme
const RK = ReactiveKernels
const V = Vector{Float64}

for (name, mean, extra) in (
        (:divide, :(q[g] .+ (b / (d * 4)) .* u .+ t .* x), ()),
        (:multiply, :(q[g] .+ (b * (d * 4)) .* u .+ t .* x), ()),
        (:grouped, :(q[g] ./ (d * 4) .+ b .* u .+ t .* x), ()),
        (:large, :(q[g] .+ (b / (d * 288230376151711744)) .* u .+ t .* x), ()),
        (:written, :(q[g] .+ ((b + d) * 4) .* u .+ t .* x), ()),
        (:inside, :(q[g] .+ ((b + d) * e) .* u .+ t .* x), (:(e::Integer),)),
        (:leading, :(q[g] .+ (d + e + b) .* u .+ t .* x), (:(e::Integer),)),
        (:fused, :(q[g] .+ muladd.(d, e, b) .* u .+ t .* x), (:(e::Integer),)),
        (:data_fused, :(q[g] .+ b .* muladd.(d, e, 1) .* u .+ t .* x), (:(e::Integer),)),
        (:narrow, :(q[g] .+ (b / (d * e)) .* u .+ t .* x), (:(e::Integer),)),
        (:promoted, :(q[g] .+ (b / ((d * 1) * e)) .* u .+ t .* x), (:(e::Integer),)))
    @eval @kernel $name(b::Float64, t::Float64, q::V, s::Float64, y::V, u::V,
                       x::V, g::Vector{Int}, d::Integer, $(extra...)) = begin
        mu = $mean
        total::Float64 = sum(plate(y, mu, s) do yi, m, si
            normal(m, si).logpdf(yi)
        end)
    end
end

@kernel cell_sum(b::Float64, t::Float64, q::V, s::Float64, y::V, u::V,
                 x::V, g::Vector{Int}, d::Integer, e::Integer) = begin
    z = plate(d, e, b, u) do dj, ej, bj, uj
        dj + ej + bj * uj
    end
    mu = q[g] .+ z .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel open_number(b::Real, t::Float64, q::V, s::Float64, y::V, x::V,
                    g::Vector{Int}, d::Integer, e::Integer) = begin
    mu = q[g] .+ ((b + d) * e) .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

for (name, term) in ((:times, :(b * d)), (:plus, :(b + d)), (:minus, :(b - d)))
    @eval @kernel $name(b::Real, t::Float64, q::V, s::Float64, y::V, x::V,
                       g::Vector{Int}, d::Int8, w::V) = begin
        mu = q[g] .* w .+ $term .+ t .* x
        total::Float64 = sum(plate(y, mu, s) do yi, m, si
            normal(m, si).logpdf(yi)
        end)
    end
end

@kernel group_term(q::AbstractVector{<:Real}, s::Float64, y::V, g::Vector{Int}, x::Vector{Int8}) = begin
    mu = q[g] .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel gathered_term(q::AbstractVector{<:Real}, t::Float64, s::Float64,
                      y::V, g::Vector{Int}, u::Vector{Int8}, x::V) = begin
    mu = q[g] .* u .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel column_term(b::Real, q::V, s::Float64, y::V, g::Vector{Int}, u::Vector{Int8}) = begin
    mu = q[g] .+ b .* u
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

for (name, f) in ((:local_number, :exp), (:local_magnitude, :abs))
    @eval @kernel $name(lb::Real, q::V, s::Float64, y::V, g::Vector{Int}, x::Vector{Int8}) = begin
        z = q[g]
        b::Real = $f(lb)
        mu = z .+ b .* x
        total::Float64 = sum(plate(y, mu, s) do yi, m, si
            normal(m, si).logpdf(yi)
        end)
    end
end

for (name, cell) in ((:local_minus, :(si - (yi - m)^2)), (:local_plus, :(si + (yi - m)^2)))
    @eval @kernel $name(lb::Real, q::V, s::Float64, y::V, g::Vector{Int}, x::Vector{Int8}) = begin
        z = q[g]
        b::Real = abs(lb)
        mu = z .+ b .* x
        total::Float64 = sum(plate(y, mu, s) do yi, m, si
            $cell
        end)
    end
end

@kernel open_column(b::Real, q::V, s::Float64, y::V, g::Vector{Int}, x) = begin
    mu = q[g] .+ b .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel boolean_column(b::Real, t::Float64, q::V, s::Float64, y::V, g::Vector{Int},
                       u::Vector{Bool}, x::V, w::V) = begin
    mu = q[g] .* w .+ (b .+ u) .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel two_terms(a::Real, b::Real, q::V, s::Float64, y::V, g::Vector{Int}, u::Vector{Int8}, w::V) = begin
    z = a .+ b .* u
    mu = q[g] .* w .+ z
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel weighted_integer(b::Int8, t::Float64, q::V, s::Float64, y::V, x::V,
                         g::Vector{Int}, d::Int8, e::Int8, w::V) = begin
    mu = q[g] .+ ((b + d) * e) .+ t .* x
    total::Float64 = sum(plate(y, mu, s .* w) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel two_numbers(b::Real, a::Float64, t::Float64, q::V, s::Float64, y::V,
                    x::V, g::Vector{Int}, d::Int8, e::Int8) = begin
    mu = q[g] .+ ((b + d + a / 2) * e) .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel small_offset(b::Float64, t::Float64, q::V, s::Float64, y::V, x::V,
                     g::Vector{Int}, f::V, u::V) = begin
    mu = q[g] .* u .+ (b .+ f) ./ 2 .+ t .* x
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

@kernel scaled_design(beta::V, s::Float64, y::V, X::Matrix{Float64}) = begin
    mu = (1.0 * X) * beta
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        normal(m, si).logpdf(yi)
    end)
end

nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 0
nodes(x::RK._PlateProgram) = nodes(x.ast)
nodes(x::RK._PlateCall) = nodes(RK._program_expression(x.program))

function eligible(fit, b, q, n; admitted = RK._ls_product_argument(b))
    stats = only(c for c in fit.constants if c isa RK._LSMixedStatistics)
    rss = RK._ls_rss_mixed(stats, q, (b, 0.0))
    @test stats.usable && admitted
    @test RK._plate_square_sum_usable(rss, n, -log(2pi)/2, -0.5)
    @test rss ≈ n rtol = 1e-12
end

function check(kernel, factors, b; qscale = 1.0, bscale = b, n = 448,
               uscale = 1.0, offset = 0.0, slope = 1.0)
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    levels = [1., 2., 4., 8.]
    y = [1., -1., -1., 1.][mod1.(j, 4)]
    u, x = uscale .* levels[g], Float64.(j)
    q = -(slope .* u[1:4] .+ offset) .* qscale
    bound = (; y, u, x, g, factors...)
    fit = prepare(kernel; bound)
    rows = prepare(kernel; bound, bound_statistics = false)
    eligible(fit, b, q, n)
    @test !any(c -> c isa RK._LSMixedStatistics, rows.constants)
    for f in (fit, rows)
        ad = prepare_ad(f, AutoEnzyme(; mode = Enzyme.Reverse), b, 0.0, q, 1.0;
                        active = (:b, :t, :q, :s))
        # Every mean equals shift. Compare derivatives in the same units even
        # when b is of order 2^-63 or 2^63. At zero all slopes vanish.
        for shift in (0.0, 0.25)
            args = (b, 0.0, q .+ shift * qscale, 1.0)
            v, (db, dt, dq, ds) = ad_value_and_gradient(ad, args...)
            r = y .- shift
            exact = -(n * log(2pi) + sum(abs2, r)) / 2
            @test f(args...) ≈ exact rtol = 1e-12
            @test v ≈ exact rtol = 1e-12
            @test bscale * db ≈ sum(r .* levels[g]) atol = 1e-9 rtol = 1e-12
            @test dt ≈ sum(r .* x) atol = 1e-9 rtol = 1e-12
            @test qscale .* dq ≈ fill(-n * shift / 4, 4) atol = 1e-9 rtol = 1e-12
            @test ds ≈ sum(abs2, r) - n atol = 1e-9 rtol = 1e-12
        end
    end
    nodes(RK.code_expr(fit))
end

@testset "bound integer products in shared and grouped columns" begin
    d = Int64(1) << 61
    w = Float64(d * 4)
    @test w == -2.0^63
    small = check(divide, (; d), w)
    @test small == check(divide, (; d), w; n = 896)
    check(divide, (; d = Int64(3)), 12.0)
    check(multiply, (; d), inv(w))
    check(grouped, (; d), 1.0; qscale = w)
    check(written, (; d), 0.0; uscale = 2.0^-63, slope = 2.0^63, bscale = 2.0^61)
    check(written, (; d = 3), -2.75; bscale = 0.25)
    @testset "promotion from $T" for T in (Int8, Int32)
        # Two narrow factors wrap. A literal one promotes before the
        # product. A large enough literal overflows even after promotion.
        a, e = T(1) << (8 * sizeof(T) - 3), T(4)
        check(narrow, (; d = a, e), Float64(a * e))
        check(grouped, (; d = a), 1.0; qscale = Float64(a * 4))
        check(promoted, (; d = a, e), Float64((a * 1) * e))
        check(divide, (; d = a), Float64(a * 4))
        check(large, (; d = T(32)), w)
        # The offset in (b + a) * e is already floating point, even when
        # the fit distributes the product and computes a * e separately.
        check(inside, (; d = a, e), 1 / e - a; bscale = 1 / e)
    end
    @testset "live operand beside $a" for a in (3, Int8(3), Int8(100))
        e = oftype(a, 2)
        check(inside, (; d = a, e), 0.5 - a; bscale = 0.5)
        check(leading, (; d = a, e = a), 1.0 - (a + a); bscale = 1.0)
        check(cell_sum, (; d = a, e = a), 1.0; offset = Float64(a + a))
        check(fused, (; d = a, e), 0.5; slope = muladd(a, e, 0.5), bscale = 1.0)
        check(data_fused, (; d = a, e), inv(Float64(muladd(a, e, 1))))
    end
end

# Inspect the actual guard installed by preparation. A comparison of
# densities alone would pass if all calls were sent to the rows.
function integer_check(fit)
    call = only(op for op in RK._kernel_ops(fit) if op isa RK._LSLocationCall)
    _, tree, _ = only(RK._ls_integer_checks(first(typeof(call).parameters)))
    @test occursin("_ls_integer_safe", string(RK.code_expr(fit)))
    Val(tree)
end

@testset "one integer in the written order of operations" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    y, x = [1., -1., -1., 1.][mod1.(j, 4)], Float64.(j)
    expected = -n * (log(2pi) + 1) / 2
    cache = RK.PreparationCache()
    function verify(d, e, inputs, safe)
        bound = (; y, x, g, d, e)
        fit = RK.prepare!(cache, open_number; bound)
        rows = prepare(open_number; bound, bound_statistics = false)
        check = integer_check(fit)
        for b in inputs
            admitted = RK._ls_integer_safe(check, b, (d, e))
            @test admitted == (b in safe)
            q = fill(-Float64((b + d) * e), 4)
            args = (b, 0.0, q, 1.0)
            @test rows(args...) ≈ expected
            @test fit(args...) ≈ expected
            admitted && eligible(fit, b, q, n; admitted)
        end
        fit
    end
    # Julia adds in the promoted type of b and d, then multiplies by e.
    # Run every input, including -68, -67, 60 and 61.
    firstfit = verify(Int8(3), Int8(2), typemin(Int8):typemax(Int8), -67:60)
    check = integer_check(firstfit)
    for b in (1.5, 1.5f0, 2.0^-600)
        q = fill(-Float64((b + Int8(3)) * Int8(2)), 4)
        eligible(firstfit, b, q, n; admitted = RK._ls_integer_safe(check, b, (Int8(3), Int8(2))))
        @test firstfit(b, 0.0, q, 1.0) ≈ expected
    end
    # The same program with a different binding changes which b is safe.
    nextfit = verify(Int8(100), Int8(2), Int8[-128, -37, -36, 1, 100], -128:-37)
    @test nextfit.f === firstfit.f
    @test firstfit(Int8(1), 0.0, fill(-8., 4), 1.0) ≈ expected
    verify(Int16(3), Int16(2), Int16[-16388, -16387, 16380, 16381], -16387:16380)
    verify(UInt8(3), UInt8(2), typemin(UInt8):typemax(UInt8), 0:124)
    # A negative Int8 already changes on conversion to UInt8. Checking
    # only the overflow flag on the converted operands misses this.
    verify(UInt8(3), UInt8(2), typemin(Int8):typemax(Int8), 0:124)
    verify(Int8(3), Int16(2), Int8[124, 125], -128:124)
end

@testset "a scalar times a bound integer column" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    y = [1., -1., -1., 1.][mod1.(j, 4)]
    q = fill(0.25, 4)
    cache = RK.PreparationCache()
    function bind(u)
        bound = (; y, g, u)
        fit = RK.prepare!(cache, column_term; bound)
        rows = prepare(column_term; bound, bound_statistics = false)
        check = integer_check(fit)
        @test any(c -> c isa RK._LSMixedStatistics && c.usable, fit.constants)
        for b in (1.5, Int8(1), Int8(40), Int8(-64), Int8(100))
            @test RK._ls_integer_safe(check, b, extrema(u)) ==
                all(v -> b*v == Float64(b)*v, u)
            @test fit(b, q, 1.0) ≈ rows(b, q, 1.0)
        end
        fit
    end
    u = Int8.(mod.(j, 2))
    small = bind(u)
    large = bind(Int8.(mod.(j, 5) .- 2))
    @test small.f === large.f
    # Each product fits, while the sum of the two live terms wraps.
    bound = (; y, g, u, w = ones(n))
    fit = prepare(two_terms; bound)
    rows = prepare(two_terms; bound, bound_statistics = false)
    @test any(c -> c isa RK._LSMixedStatistics && c.usable, fit.constants)
    @test fit(Int8(100), Int8(40), q, 1.0) ≈ rows(Int8(100), Int8(40), q, 1.0)
end

@testset "a floating term or column with an open declaration" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    y = [1., -1., -1., 1.][mod1.(j, 4)]
    q = fill(0.25, 4)
    for (spec, x, inputs) in ((local_number, Int8.(j), (0.0, 0.0f0)),
                              (local_magnitude, Int8.(j), (-1.0, Int8(-100))),
                              (local_minus, Int8.(j), (-1.0, Int8(-100))),
                              (local_plus, Int8.(j), (-1.0, Int8(-100))),
                              (open_column, Float64.(j), (1, 1.5)))
        bound = (; y, g, x)
        fit = prepare(spec; bound)
        rows = prepare(spec; bound, bound_statistics = false)
        region = only(r.op for r in fit.plan.recipes if r.op isa RK._LSRegion)
        stats = only(c for c in fit.constants if c isa RK._LSMixedStatistics)
        @test stats.usable
        @test occursin("_ls_rss", string(RK.code_expr(fit)))
        call = only(r.op for r in region.fast.recipes if r.op isa RK._LSLocationCall)
        for input in inputs
            b = spec === local_number ? exp(input) : spec === open_column ? input : abs(input)
            if spec === open_column
                @test RK._ls_integer_safe(integer_check(fit), b, (x,))
                @test RK._ls_integer_safe(integer_check(fit), b, (Float64[],))
            end
            loc = call(stats, y, g, x, q, b)
            magnitude = spec !== local_number && spec !== open_column
            if magnitude && b isa Int8
                @test !RK._ls_inside_floating(loc)
            else
                @test RK._ls_inside_floating(loc)
                rss = RK._ls_rss(loc)
                @test RK._plate_square_sum_usable(rss, n, -log(2pi)/2, -0.5)
                @test rss ≈ sum(abs2, y .- (q[g] .+ b .* x))
            end
            args = (input, q, 1.0)
            @test isfinite(fit(args...))
            @test fit(args...) ≈ rows(args...)
            if magnitude
                # The normal law and both literal signs must
                # take the same arm in the primal and ordinary reverse.
                r = y .- (q[g] .+ b .* x)
                scale = spec === local_plus ? -2.0 : spec === local_minus ? 2.0 : 1.0
                dq = scale .* [sum(r[h:4:n]) for h in 1:4]
                ds = spec === local_magnitude ? sum(abs2, r) - n : Float64(n)
                for f in (fit, rows)
                    ad = prepare_ad(f, AutoEnzyme(; mode = Enzyme.Reverse), args...; active = (:q, :s))
                    v, (gradq, grads) = ad_value_and_gradient(ad, args...)
                    @test v ≈ rows(args...)
                    @test gradq ≈ dq
                    @test grads ≈ ds
                end
            end
        end
    end
    u = Bool[isodd(i) for i in j]
    bound = (; y, g, u, x = Float64.(j), w = ones(n))
    fit = prepare(boolean_column; bound)
    rows = prepare(boolean_column; bound, bound_statistics = false)
    check = integer_check(fit)
    @test any(c -> c isa RK._LSMixedStatistics && c.usable, fit.constants)
    for b in (Int8(1), Int8(127))
        @test RK._ls_integer_safe(check, b, extrema(u)) == (b == 1)
        @test fit(b, 0.0, q, 1.0) ≈ rows(b, 0.0, q, 1.0)
    end
end

@testset "a live number can itself be an integer" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    d, e = Int8(100), Int8(2)
    bound = (; y = [1., -1., -1., 1.][mod1.(j, 4)], x = Float64.(j), g, d, e)
    fit = prepare(open_number; bound)
    rows = prepare(open_number; bound, bound_statistics = false)
    mixed = prepare(two_numbers; bound)
    literal = prepare(two_numbers; bound, bound_statistics = false)
    @test any(c -> c isa RK._LSMixedStatistics && c.usable, mixed.constants)
    @test !RK._ls_integer_safe(integer_check(mixed), Int8(1), ())
    scaled = (; bound..., w = ones(n))
    weighted = prepare(weighted_integer; bound = scaled)
    @test weighted(Int8(100), 0.0, zeros(4), 1.0) ≈ rows(Int8(100), 0.0, zeros(4), 1.0)
    for b in (1.5, Int8(100))
        q = fill(-Float64((b + d) * e), 4)
        b isa Float64 && eligible(fit, b, q, n)
        expected = -n * (log(2pi) + 1) / 2
        @test rows(b, 0.0, q, 1.0) ≈ expected
        @test fit(b, 0.0, q, 1.0) ≈ expected
        # A floating term after b + d cannot prevent a wrap in that sum.
        args = (b, 0.5, 0.0, fill(-((b + d + 0.25) * e), 4), 1.0)
        @test literal(args...) ≈ expected
        @test mixed(args...) ≈ expected
    end
end

@testset "one integer operation with an open live term" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    d = Int8(100)
    y, x = [1., -1., -1., 1.][mod1.(j, 4)], Float64.(j)
    bound = (; y, x, g, d, w = ones(n))
    for (spec, op) in ((times, *), (plus, +), (minus, -))
        fit = prepare(spec; bound)
        rows = prepare(spec; bound, bound_statistics = false)
        for b in (1.5, op === (-) ? Int8(-100) : Int8(100))
            q = fill(-Float64(op(b, d)), 4)
            b isa Float64 && eligible(fit, b, q, n)
            @test fit(b, 0.0, q, 1.0) ≈ rows(b, 0.0, q, 1.0)
        end
    end
    # Four rows per group suffice for a simple product, even with its guard.
    g = repeat(1:4, 4)
    bound = (; y = Float64.(1:16), g, x = Int8.(1:16))
    fit = prepare(group_term; bound)
    rows = prepare(group_term; bound, bound_statistics = false)
    @test any(c -> c isa RK._LSStatistics && c.usable, fit.constants)
    q = fill(1.5, 4)
    @test fit(q, 1.0) ≈ rows(q, 1.0)
    @test !RK._ls_integer_safe(integer_check(fit), fill(Int8(1), 4), ())
    # normal requires a Float64 location. The integer product alone
    # must reach that same input check with and without the fit.
    @test_throws MethodError rows(fill(Int8(100), 4), 1.0)
    @test_throws MethodError fit(fill(Int8(100), 4), 1.0)
end

@testset "a gathered product before a floating term" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    u, x = Int8.(j), Float64.(j).^2 ./ 16
    y = [1., -1., -1., 1.][mod1.(j, 4)]
    bound = (; y, g, u, x)
    fit = prepare(gathered_term; bound)
    rows = prepare(gathered_term; bound, bound_statistics = false)
    check = integer_check(fit)
    stats = only(c for c in fit.constants if c isa RK._LSMixedStatistics)
    @test stats.usable
    t = 0.125
    for b in (1.5, Int8(1), Int8(100))
        q = fill(b, 4)
        # Julia multiplies in the type of q and u before adding t*x.
        rss = sum(i -> abs2(y[i] - (q[g[i]] * u[i] + t * x[i])), 1:n)
        expected = -(n * log(2pi) + rss) / 2
        @test RK._ls_integer_safe(check, q, ()) == (b isa Float64)
        if b isa Float64
            fitted = RK._ls_rss_mixed(stats, q, (t,))
            @test fitted ≈ rss
            @test RK._plate_square_sum_usable(fitted, n, -log(2pi)/2, -0.5)
        end
        @test rows(q, t, 1.0) ≈ expected
        @test fit(q, t, 1.0) ≈ expected
    end
end

@testset "floating offsets and designs retain their fits" begin
    n = 448
    g, j = mod1.(1:n, 4), cld.(1:n, 4)
    y, x = [1., -1., -1., 1.][mod1.(j, 4)], Float64.(j)
    # A tiny offset is never multiplied by a live number.
    bound = (; y, x, g, f = fill(exp(-450.0), n), u = ones(n))
    fit = prepare(small_offset; bound)
    rows = prepare(small_offset; bound, bound_statistics = false)
    q = fill(-0.5, 4)
    eligible(fit, 1.0, q, n)
    @test fit(1.0, 0.0, q, 1.0) ≈ rows(1.0, 0.0, q, 1.0)
    let bound = (; y, X = reshape(x, n, 1))
        fit = prepare(scaled_design; bound)
        rows = prepare(scaled_design; bound, bound_statistics = false)
        @test any(c -> c isa RK._LSStatistics && c.usable, fit.constants)
        @test fit([0.25], 1.0) ≈ rows([0.25], 1.0)
    end
end
end
