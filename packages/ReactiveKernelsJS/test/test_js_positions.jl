module JsPositionsTests
# `any`, `all`, `argmin`, `argmax`, `findmin` and `findmax` along a dimension in
# JavaScript: each kernel of the shared fixture run in Node and compared with
# its native `prepare`.
using ReactiveKernels, Test
import ReactiveKernelsJS
using ReactiveKernels: js_source, js_run
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "reductions_along_dimension.jl"))

@kernel along_position(x::Matrix{Float64}, i::Int64) = begin
    at = argmin(x; dims = 2)[i]
    out = x[at] + at[2]
end
@kernel along_two_axes(x::Matrix{Float64}) = begin
    out = argmin(x; dims = (1, 2))
end

@testset "reductions along a dimension in JavaScript" begin
    @test_throws "`dims = 1` and `dims = 2` translate" js_source(along_two_axes; want = :out)
    sources = Dict(name => js_source(kernel; want = :out, name) for (name, kernel, _) in ALONG_CASES)
    single = js_source(along_position; want = :out, name = :along_position)
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
        return
    end
    for vectors in (:array, :float64array), name in unique(first.(ALONG_CASES))
        cases = [(k, given) for (n, k, given) in ALONG_CASES if n === name]
        outcomes = js_run(sources[name], name, [given for (_, given) in cases]; vectors)
        for ((kernel, given), outcome) in zip(cases, outcomes)
            @test outcome.error === nothing && !outcome.inputs_mutated &&
                isequal(outcome.value, prepare(kernel; want = :out)(given...))
        end
    end
    @test only(js_run(single, :along_position, [([3.0 1.0; 2.0 5.0], 2)])).value == 3.0
    # A vector without entries has no smallest one: the error Julia raises.
    raised = try findmin(Float64[]) catch e; string(nameof(typeof(e))) end
    @test only(js_run(sources[:along_vector], :along_vector, [(Float64[],)])).error == raised
end
end
