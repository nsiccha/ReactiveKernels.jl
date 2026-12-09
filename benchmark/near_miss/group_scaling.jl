# Family C with the same observations in two row orders. In particular, the
# covariates and responses travel with the group labels when shuffling.
include("harness.jl")
include("factor_variants.jl")

function group_scaling(law, n, levels, keytype; declared_levels = nothing)
    rng = MersenneTwister(42)
    g = keytype[1 + (i - 1) * levels ÷ n for i in 1:n]
    x = randn(rng, n)
    y = law === :bernoulli ? rand(rng, 0:1, n) :
        law === :poisson ? rand(rng, 0:6, n) : randn(rng, n)
    for (order, rows) in ((:sorted, 1:n), (:shuffled, randperm(rng, n)))
        model, inputs, obs = factor_case(law, :full, x[rows], nothing, g[rows], y[rows]; declared_levels)
        t = @timed begin
            p = model(; inputs...) | obs
            b = build_kernel(p)
            u = 0.1 .* randn(MersenneTwister(1), b.layout.total)
            q = prepare_sampler(b, p, u; backend = BACKEND)
            (; q, u)
        end
        (; q, u) = t.value
        grad = similar(u)
        v, _ = sampler_value_and_gradient!(q, grad, u)
        isfinite(v) && all(isfinite, grad) || error("nonfinite result for $law ($n, $levels)")
        den = @b $q($u) seconds=0.1
        ad = @b sampler_value_and_gradient!($q, $grad, $u) seconds=0.1
        @printf("%s %d %d %d %s %s %.4f %.1f %.1f %d %d\n", law, n, min(levels,n),
            something(declared_levels,levels), keytype, order,
            t.time, den.time * 1e9, ad.time * 1e9, den.bytes, ad.bytes)
        flush(stdout)
    end
end

rows = isempty(ARGS) ? [2000, 20000] : parse.(Int, split(ARGS[1], ','))
laws = length(ARGS) < 2 ? [:normal, :bernoulli, :poisson, :student] : Symbol.(split(ARGS[2], ','))
println("law rows occupied_levels declared_levels key order prep_s density_ns value_gradient_ns density_bytes gradient_bytes")
for n in rows, law in laws
    for k in sort!(unique!([min(n, 5000), min(n, 500), min(n, 50), (max(1, n ÷ m) for m in (2, 5, 8, 50))...]))
        group_scaling(law, n, k, Int)
    end
    group_scaling(law, n, min(n, 50), Int32)
    n < 5000 && group_scaling(law, n, 5000, Int; declared_levels = 5000)
end

# The native gather keeps the input key representation. This also exercises
# label-valued plate operands that do not occur in the factor-model surface.
@kernel grouped_residual(q::Vector{Float64}, g, h, x) = begin
    a = ReactiveKernels._readonly_gather(q, g)
    b = ReactiveKernels._readonly_gather(q, h)
    terms = plate(a, b, x) do u, v, z
        -0.5 * (z - u - v)^2
    end
    total::Float64 = sum(terms)
    return total
end
@kernel grouped_labels(q::Vector{Float64}, labels, target) = begin
    terms = plate(labels, Ref(target)) do x, t
        isequal(x, t) ? q[1] : q[2]
    end
    total::Float64 = sum(terms)
    return total
end

function residual_loop(q, bound)
    (; g, h, x) = bound
    total = 0.0
    @inbounds for i in eachindex(x)
        d = x[i] - q[g[i]] - q[h[i]]
        total -= 0.5 * d^2
    end
    total
end

function label_loop(q, bound)
    total = 0.0
    for label in bound.labels
        total += isequal(label, bound.target) ? q[1] : q[2]
    end
    total
end

function time_key_reference(f, q, bound, expected, expected_gradient)
    g = zero(q)
    function vg()
        fill!(g, 0.0)
        last(Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
                             Enzyme.Duplicated(q, g), Enzyme.Const(bound)))
    end
    @assert vg() ≈ expected && g ≈ expected_gradient
    den = @b $f($q, $bound) seconds=0.1
    ad = @b $vg() seconds=0.1
    den.time * 1e9, ad.time * 1e9
end

function time_keys(name, model, ref, bound, q, expected, expected_gradient)
    k = prepare(model; bound, exemplars = (q,))
    ad = prepare_ad(k, BACKEND, q; active = :q, native_forward_batch = false)
    grad = similar(q)
    ad_value_and_gradient!(ad, grad, q)
    @assert k(q) ≈ expected && grad ≈ expected_gradient
    den = @b $k($q) seconds=0.1
    vg = @b ad_value_and_gradient!($ad, $grad, $q) seconds=0.1
    hd, hg = time_key_reference(ref, q, bound, expected, expected_gradient)
    @printf("%-24s %d %.1f %.1f %d %d %.1f %.1f\n", name, length(first(bound)),
        den.time * 1e9, vg.time * 1e9, den.bytes, vg.bytes, hd, hg)
end

println("native_binding rows density_ns value_gradient_ns density_bytes gradient_bytes hand_density_ns hand_value_gradient_ns")
for n in rows
    rng = MersenneTwister(42)
    x = randn(rng, n)
    for (name, g, h) in (("crossed", rand(rng, 1:10, n), rand(rng, 1:5, n)),
                          ("range", 1:n, 1:n))
        q = randn(rng, max(maximum(g), maximum(h)))
        d = x .- q[g] .- q[h]
        grad = zero(q)
        for i in eachindex(d)
            grad[g[i]] += d[i]
            grad[h[i]] += d[i]
        end
        time_keys(name, grouped_residual, residual_loop, (; g, h, x), q, -0.5 * sum(abs2, d), grad)
    end
    q = [0.8, -0.5]
    for (labels, target) in ((rand(rng, ["a", "b", "c"], n), "b"),
                             (rand(rng, Union{Missing,Int}[1, missing, 3], n), missing))
        m = count(isequal(target), labels)
        grad = Float64[m, n - m]
        time_keys(string(eltype(labels)), grouped_labels, label_loop, (; labels, target),
                  q, dot(q, grad), grad)
    end
end
