# Sibling spellings of row-invariant arithmetic. Run with the near-miss
# consumer environment: julia --project=<env> summed_terms.jl [rows].
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, ADTypes, Chairmarks, Random, Printf

@kernel power_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        -0.5 * ((xi - mu) / s)^2 - log(s)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel abs2_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        -0.5 * abs2((xi - mu) / s) - log(s)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel product_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        z = (xi - mu) / s
        -0.5 * (z * z) - log(s)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel normlogpdf_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        -(log(2pi) + abs2((xi - mu) / s)) / 2 - log(s)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel short_circuit_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        scale = s == 0 && xi == mu ? 1.0 : s
        -0.5 * ((xi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel nested_guard_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        scale = s == 0 ? (xi == mu ? 1.0 : s) : s
        -0.5 * ((xi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel ifelse_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        scale = ifelse(s == 0, ifelse(xi == mu, 1.0, s), s)
        -0.5 * ((xi - mu) / scale)^2 - log(scale)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel custom_left(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        s * (sin(xi - mu) * cos(xi))
    end
    total::Float64 = sum(lp)
    return total
end

# A user-authored log-density factor with two varying transcendental terms.
@kernel wave_factor(location::Float64, weight::Float64) = begin
    logpdf(x::Float64)::Float64 = sin(x - location) * (weight * cos(x))
end

@kernel custom_nested(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        wave_factor(mu, s).logpdf(xi)
    end
    total::Float64 = sum(lp)
    return total
end

# Two coefficients shared across the rows of an authored quadratic factor.
@kernel quadratic_factor(location::Float64, weight::Float64) = begin
    logpdf(x::Float64)::Float64 = (weight * x) * x + location * x
end

@kernel quadratic_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        quadratic_factor(mu, s).logpdf(xi)
    end
    total::Float64 = sum(lp)
    return total
end

@kernel scaled_quadratic_factor(location::Float64, scale::Float64) = begin
    logpdf(x::Float64)::Float64 = (x / scale) * x + location * x
end

@kernel scaled_quadratic_cell(x::Vector{Float64}, mu::Float64, s::Float64) = begin
    lp = plate(x) do xi
        scaled_quadratic_factor(mu, s).logpdf(xi)
    end
    total::Float64 = sum(lp)
    return total
end

function hand_scaled_quadratic(x, mu, s)
    total = 0.0
    @inbounds @simd for xi in x
        total += (xi / s) * xi + mu * xi
    end
    total
end

function hand_quadratic(x, mu, s)
    total = 0.0
    @inbounds @simd for xi in x
        total += (s * xi) * xi + mu * xi
    end
    total
end

function hand_normal(x, mu, s)
    total = 0.0
    @inbounds @simd for xi in x
        total += -0.5 * ((xi - mu) / s)^2 - log(s)
    end
    total
end

function hand_custom(x, mu, s)
    total = 0.0
    @inbounds @simd for xi in x
        total += s * (sin(xi - mu) * cos(xi))
    end
    total
end

# These two loops are timing controls on the moderate benchmark inputs.
# The literal loops above give the numerical reference at the range limits.
function hand_normal_factored(x, mu, s)
    rss = 0.0
    @inbounds @simd for xi in x
        rss += abs2(xi - mu)
    end
    -0.5 * rss / s^2 - length(x) * log(s)
end

function hand_custom_factored(x, mu, s)
    total = 0.0
    @inbounds @simd for xi in x
        total += sin(xi - mu) * cos(xi)
    end
    s * total
end

function value_gradient!(dx, f, x, mu, s)
    fill!(dx, 0)
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
        Enzyme.Duplicated(x, dx), Enzyme.Active(mu), Enzyme.Active(s))
end

function hand_guard(x, mu, s)
    total = 0.0
    for xi in x
        divisor = s == 0 && xi == mu ? 1.0 : s
        total += -0.5 * ((xi - mu) / divisor)^2 - log(divisor)
    end
    total
end

hand_normlogpdf(x, mu, s) = hand_normal(x, mu, s) - length(x) * (0.5 * log(2pi))

function check_cell(f, reference, x, mu, s)
    dx, dr = zero(x), zero(x)
    gf, vf = value_gradient!(dx, f, x, mu, s)
    gr, vr = value_gradient!(dr, reference, x, mu, s)
    agrees(v,w) = isequal(v,w) || isapprox(v,w; rtol=1e-11, atol=1e-13)
    @assert agrees(vf,vr) && agrees(gf[2],gr[2]) && agrees(gf[3],gr[3]) && all(agrees.(dx,dr))
end

function time_cell(label, f, x)
    mu, s = 0.2, 1.3
    dx = zero(x)
    elapsed = @elapsed begin
        _, value = value_gradient!(dx, f, x, mu, s)
    end
    dens = @b $f($x, $mu, $s) seconds=0.25
    grad = @b value_gradient!($dx, $f, $x, $mu, $s) seconds=0.25
    @printf("%-20s %6i %14.5f %10.0f %10.0f %8.3f\n", label, length(x),
            value, dens.time * 1e9, grad.time * 1e9, elapsed)
    flush(stdout)
end

@kernel affine_scale(x::Vector{Float64}, s::Float64) = begin
    cells = plate(x) do xi
        s * xi
    end
    total::Float64 = sum(cells)
    return total
end

@kernel affine_shift(x::Vector{Float64}, s::Float64) = begin
    cells = plate(x) do xi
        xi + s
    end
    total::Float64 = sum(cells)
    return total
end

function bound_gradient(f, s)
    Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active, Enzyme.Active(s))
end

function time_bound_affine(n)
    x = randn(MersenneTwister(42), n)
    s = 1.25
    for (label, model, op) in (("bound s*x", affine_scale, *), ("bound x+s", affine_shift, +))
        f = prepare(model; bound=(; x))
        reference = scalar -> sum(xi -> op(xi,scalar), x)
        ((ds,), v), (dr, vr) = bound_gradient(f,s), bound_gradient(reference,s)
        @assert isapprox(v,vr; rtol=1e-11) && isapprox(ds,only(dr); rtol=1e-11)
        dens = @b $f($s) seconds=0.25
        grad = @b bound_gradient($f,$s) seconds=0.25
        @printf("%-20s %6i %14.5f %10.0f %10.0f\n",label,n,v,dens.time*1e9,grad.time*1e9)
    end
end

hierarchy = @rkppl begin
    mu ~ Normal(0, 2)
    tau ~ Exponential(1.0)
    theta[1:J] .~ Normal.(mu, tau)
end

function hand_hierarchy(u, m, t, rows)
    mu, logtau = u[m], u[t]
    tau = exp(logtau)
    normal_constant = 0.5 * log(2pi)
    value = -0.5 * (mu / 2)^2 - log(2.0) - normal_constant - tau + logtau
    @inbounds @simd for j in rows
        value += -0.5 * ((u[j] - mu) / tau)^2 - logtau - normal_constant
    end
    value
end

function compare_prior(q, u, layout)
    entry(name) = only(e for e in layout.entries if e.name === name)
    theta = entry(:theta)
    rows = range(theta.offset; length=theta.size)
    m, t = entry(:mu).offset, entry(:tau).offset
    g, gr = zero(u), zero(u)
    sampler_value_and_gradient!(q, g, u)
    function reference!()
        fill!(gr, 0)
        last(Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(hand_hierarchy),
            Enzyme.Active, Enzyme.Duplicated(u,gr), Enzyme.Const(m), Enzyme.Const(t), Enzyme.Const(rows)))
    end
    vr = reference!()
    @assert isapprox(q(u), vr; rtol=1e-12) && isapprox(g, gr; rtol=1e-12)
    d = @b hand_hierarchy($u,$m,$t,$rows) seconds=0.25
    dg = @b $reference!() seconds=0.25
    @printf("%-20s %6i %14.5f %10.0f %10.0f\n", "hand theta prior", length(rows),
            vr, d.time * 1e9, dg.time * 1e9)
end

function time_hierarchy(J)
    plan = hierarchy(; J) | (;)
    built = build_kernel(plan)
    u = 0.1 .* randn(MersenneTwister(12), built.layout.total)
    g = similar(u)
    elapsed = @elapsed begin
        q = prepare_sampler(built, plan, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value = q(u)
        sampler_value_and_gradient!(q, g, u)
    end
    dens = @b $q($u) seconds=0.25
    grad = @b sampler_value_and_gradient!($q, $g, $u) seconds=0.25
    @printf("%-20s %6i %14.5f %10.0f %10.0f %8.3f\n", "theta prior", J, value,
            dens.time * 1e9, grad.time * 1e9, elapsed)
    compare_prior(q, u, built.layout)
    flush(stdout)
end

const TERM_KERNELS = (; power_cell, abs2_cell, product_cell, normlogpdf_cell, short_circuit_cell,
                       nested_guard_cell, ifelse_cell, custom_left, custom_nested, quadratic_cell, scaled_quadratic_cell)

if abspath(PROGRAM_FILE) == @__FILE__
    x = randn(MersenneTwister(11), isempty(ARGS) ? 2000 : parse(Int, first(ARGS)))
    println("variant                rows          value    dens_ns    grad_ns  first_s")
    references = (hand_normal, hand_normal, hand_normal, hand_normlogpdf, hand_guard,
                  hand_guard, hand_guard, hand_custom, hand_custom, hand_quadratic, hand_scaled_quadratic)
    for ((name, kernel), reference) in zip(pairs(TERM_KERNELS), references)
        f = prepare(kernel)
        check_cell(f, reference, x, 0.2, 1.3)
        check_cell(f, reference, Float64[], 0.2, 1.3)
        if reference === hand_guard || reference === hand_custom
            check_cell(f, reference, [0.2], 0.2, 0.0)
        end
        time_cell(string(name), f, x)
    end
    time_cell("hand Normal", hand_normal, x)
    time_cell("hand custom", hand_custom, x)
    time_cell("hand quadratic", hand_quadratic, x)
    time_cell("hand scaled quadratic", hand_scaled_quadratic, x)
    time_cell("hand Normal factored", hand_normal_factored, x)
    time_cell("hand custom factored", hand_custom_factored, x)
    foreach(time_hierarchy, (50, 5000))
    foreach(time_bound_affine, (2000, 200000))
end
