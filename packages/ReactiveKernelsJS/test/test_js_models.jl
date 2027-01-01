module TestJSModels
# Three posteriordb models as JavaScript modules, with their data passed in the call and
# bound: the log density and its gradient in Node against native `prepare`.
# ReactiveKernelsPPLExamples runs this file, since it holds the models.
using ReactiveKernels, Test
import ReactiveKernelsJS
using ReactiveKernelsDerivatives: gradient_kernel
using ReactiveKernelsPPLExamples: BonesModelExample, GpcmLatentRegIrtExample, LDAExample
using ReactiveKernels: js_source, js_run

const B, G, L = BonesModelExample, GpcmLatentRegIrtExample, LDAExample
steps = zeros(Int, G.GPCM_LR_I)
foreach((i, y) -> steps[i] = max(steps[i], y), G.GPCM_LR_II, G.GPCM_LR_Y)
const MODELS = (
    bones_model = (B.build_bones_model_graph(), B.BONES_NCHILD,
                   (; GRADE = B.BONES_GRADE, GAMMA = B.BONES_GAMMA, DELTA = B.BONES_DELTA, NCAT = B.BONES_NCAT)),
    gpcm_latent_reg_irt = (G.build_gpcm_latent_reg_irt_graph(), G.GPCM_LR_I + sum(steps) - 1 + sum(size(G.GPCM_LR_W)),
                           (; ii = G.GPCM_LR_II, jj = G.GPCM_LR_JJ, y = G.GPCM_LR_Y, W = G.GPCM_LR_W, I = G.GPCM_LR_I)),
    lda = (L.build_lda_graph(), 15, (; doc = [1, 1, 2, 2, 3, 3, 1, 2], w = [1, 2, 3, 4, 1, 2, 3, 4],
                                     alpha = [0.7, 1.3, 0.9], beta = [0.5, 1.0, 1.5, 0.8], M = 3)))

flat(x::Real) = [Float64(x)]
flat(x) = reduce(vcat, map(flat, collect(x)); init = Float64[])

@testset "$what of $name in JavaScript" for (name, (model, dim, data)) in pairs(MODELS), what in (:value, :gradient)
    density = extract(model; have = (:unconstrained, keys(data)...), want = :posterior)
    kernel = what === :value ? density : gradient_kernel(density; active = :unconstrained)
    called, bound = js_source(kernel), js_source(prepare(kernel; bound = data))
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        points = [0.1 .* sin.(1.0:dim), 0.5 .* cos.(1.0:dim)]
        native = [flat(prepare(kernel)(q, data...)) for q in points]
        @test all(v -> all(isfinite, v), native)
        for (source, inputs) in ((called, [(q, data...) for q in points]), (bound, [(q,) for q in points]))
            for (outcome, value) in zip(js_run(source, :kernel, inputs), native)
                @test outcome.error === nothing && !outcome.inputs_mutated
                @test outcome.error === nothing && isapprox(flat(outcome.value), value; rtol = 1e-13)
            end
        end
        what === :gradient || continue
        # an independent reference for the gradient itself
        f = prepare(density)
        slope(q, i) = (d = zeros(dim); d[i] = 1e-6; (f(q .+ d, data...) - f(q .- d, data...)) / 2e-6)
        @test isapprox(last(native[1], dim), [slope(points[1], i) for i in 1:dim]; rtol = 1e-6)
    end
end
end
