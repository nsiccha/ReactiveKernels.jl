# Family F uses the same cell and data for the RK reductions. Binding the
# observations also tests whether the fold reaches duplicate-row grouping.
using Statistics: mean
using LogExpFunctions: logsumexp

macro foldprobe(signature, reduction)
    esc(quote
        @kernel $signature = begin
            lp = plate(x, Ref(a)) do xi, a
                cell::Float64 = -(xi - a)^2
                cell
            end
            total = $reduction
            return total
        end
    end)
end
@foldprobe fold_sum(x, a::Float64) sum(lp)
@foldprobe fold_init(x, a::Float64) sum(lp; init = 0.0)
@foldprobe fold_identity(x, a::Float64) sum(identity, lp)
@foldprobe fold_plus(x, a::Float64) reduce(+, lp)
@foldprobe fold_mean(x, a::Float64) mean(lp)
@foldprobe fold_logsumexp(x, a::Float64) logsumexp(lp)
@foldprobe fold_dot(x, w, a::Float64) dot(w, lp)
@kernel fold_nested(x, a::Float64) = begin
    blocks = plate(x, Ref(a)) do block, a
        lp = plate(block, Ref(a)) do xi, a
            -(xi - a)^2
        end
        sum(lp)
    end
    return sum(blocks)
end

function probe_fold(name, spec, bound, n)
    occursin(PROBE_FILTER, name) || return
    a = 0.375
    k = prepare(spec; bound, exemplars = (a,))
    ad = prepare_ad(k, BACKEND, a; active = :a)
    value, gradient = ad_value_and_gradient(ad, a)
    primal = @b $k($a) seconds=0.25
    reverse = @b ad_value_and_gradient($ad, $a) seconds=0.25
    report(ProbeResult("F-fold", name, 1, value, abs(gradient), primal.time * 1e9,
                       reverse.time * 1e9, Int(reverse.allocs), ""), n)
end

# Plain loops for the two different per-row workloads. Keep the weights
# argument out of the ordinary sum loop so its memory traffic is comparable.
function fold_reference(a, x)
    s = 0.0
    @simd for xi in x
        s -= (xi - a)^2
    end
    s
end
function fold_reference(a, x, w)
    s = 0.0
    @simd for i in eachindex(x, w)
        s -= w[i] * (x[i] - a)^2
    end
    s
end

function probe_fold_reference(name, data, n)
    occursin(PROBE_FILTER, name) || return
    a = 0.375
    f(t) = fold_reference(t, data...)
    reverse(t) = Enzyme.autodiff(Enzyme.ReverseWithPrimal, f, Enzyme.Active, Enzyme.Active(t))
    (gradient,), value = reverse(a)
    primal = @b $f($a) seconds=0.25
    grad = @b $reverse($a) seconds=0.25
    report(ProbeResult("F-hand", name, 1, value, abs(gradient), primal.time * 1e9,
                       grad.time * 1e9, Int(grad.allocs), ""), n)
end

function probe_folds(xs, weights)
    n = length(xs)
    probe_fold_reference("F13 hand sum", (xs,), n)
    probe_fold_reference("F14 hand dot", (xs, weights), n)
    for (label, spec) in (("F0 sum", fold_sum), ("F1 init", fold_init),
            ("F2 identity", fold_identity), ("F3 reduce", fold_plus),
            ("F4 mean", fold_mean), ("F5 logsumexp", fold_logsumexp))
        probe_fold(label, spec, (; x = xs), n)
    end
    probe_fold("F6 dot", fold_dot, (; x = xs, w = weights), n)
    probe_fold("F7 multiple axes", fold_sum, (; x = reshape(xs, :, 2)), n)
    probe_fold("F8 nested", fold_nested, (; x = collect(eachcol(reshape(xs, :, 2)))), n)
end

fold_normal_logdensity(y, a) = -0.5 * (log(2π) + (y - a)^2)

function probe_model_folds(x, y, w)
    model = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1.0)
    end
    weighted = @rkppl begin
        a ~ Normal(0, 1)
        y .~ weighted.(Normal.(a, 1.0), w)
    end
    mixture = @rkppl begin
        a ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a, 2.0)), Ref([0.3, 0.7]))
    end
    hand = @rkppl begin
        a ~ Normal(0, 1)
        y .~ LogDensity.(fold_normal_logdensity, a)
    end
    for (name, m, inputs, retain) in (("F9 observation", model, (;), ()),
            ("F10 retained", model, (;), (:pointwise,)),
            ("F11 weighted", weighted, (; w), ()),
            ("F12 mixture", mixture, (; x), ()),
            ("F15 authored density", hand, (;), ()))
        record(probe("F-model", name, m, inputs, (; y); retain))
    end
end
