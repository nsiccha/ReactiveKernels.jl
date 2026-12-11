# `prepare_ad(...; progress)` shows its preparation phases on a Treebars node
# and changes no result (snag prepare-sampler-def4938a).
using ReactiveKernels
using DifferentiationInterface
import Enzyme
import Treebars
using Test

_progress_labels(state) = state === nothing ? String[] :
    vcat(String[string(get(state, "description", ""))],
         (_progress_labels(child) for child in get(state, "children", ()))...)

@testset "prepare_ad shows its phases on a progress node" begin
    spec = @kernel progress_score(x::Vector{Float64}) = begin
        score = sum(abs2, x) + sum(sin, x)
    end
    x = [0.3, -1.2, 2.0]
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    plain = prepare_ad(spec, backend, x; active = :x, want = :score,
                       type_stability_level = :all)
    expected = ad_value_and_gradient(plain, x)

    root = Treebars.with_progress(:state; description = "prepare") do node
        prepared = prepare_ad(spec, backend, x; active = :x, want = :score,
                              type_stability_level = :all, progress = node)
        @test ad_value_and_gradient(prepared, x) == expected
        node
    end
    labels = _progress_labels(Treebars.progress_state(root))
    phases = ["build the program to differentiate", "check its type stability",
              "prepare, compile and check the derivative"]
    @test all(in(labels), phases)
    @test issorted(map(phase -> findfirst(==(phase), labels), phases))

    # The low-level kernel method takes the same keyword.
    kernel = prepare(spec; have = :x, want = :score)
    low = Treebars.with_progress(:state; description = "prepare") do node
        prepared = prepare_ad(kernel, backend, x; active = :x, progress = node)
        @test ad_value_and_gradient(prepared, x) == expected
        node
    end
    @test all(in(_progress_labels(Treebars.progress_state(low))), phases)

    # `progress = nothing` (the default) records nothing.
    @test ad_value_and_gradient(
        prepare_ad(spec, backend, x; active = :x, want = :score, progress = nothing),
        x) == expected
end
