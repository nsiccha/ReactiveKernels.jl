module TestJSDottedKeywords

# `f.(x; k = v)` calls `f(entry; k = v)` for each entry: only the arguments before the `;` are
# broadcast, and `v` is computed once and passed whole, as Julia does it.

using ReactiveKernels
using ReactiveKernelsJS
using Test

@traceable js_dk_shifted(x; by = 0.0) = x + by
@traceable js_dk_centred(x; ref) = x - sum(ref) / length(ref)
@traceable js_dk_line(x, a; b = 1.0, c = 2.0) = a * x + b - 3c
@traceable js_dk_checked(x; least) = x < least ? throw(DomainError(x)) : sqrt(x - least)

@kernel js_dk_number(x::Vector{Float64}, a::Float64) = begin
    y = js_dk_shifted.(x; by = a)
end
@kernel js_dk_total(x::Vector{Float64}, a::Float64) = begin
    y = sum(js_dk_shifted.(x; by = 2a + sum(x)))
end
@kernel js_dk_array(x::Vector{Float64}, w::Vector{Float64}) = begin
    y = js_dk_centred.(x; ref = w)
end
@kernel js_dk_two(x::Vector{Float64}, a::Float64) = begin
    y = js_dk_line.(x, a; c = x[1])
end
@kernel js_dk_fused(x::Vector{Float64}, a::Float64) = begin
    y = 2 .* js_dk_shifted.(js_dk_line.(x, x; b = a); by = 1.0) .- x
end
@kernel js_dk_matrix(x::Matrix{Float64}, a::Float64) = begin
    y = js_dk_shifted.(x; by = a)
end
@kernel js_dk_entry(a::Float64, b::Float64) = begin
    y = js_dk_shifted.(a; by = b)
end
@kernel js_dk_error(x::Vector{Float64}, a::Float64) = begin
    y = js_dk_checked.(x; least = a)
end

@testset "js_source: a dotted call with keywords" begin
    vectors = ([0.5, -1.25, 2.0], [3.0], Float64[])
    numbers = [(x, a) for x in vectors for a in (1.5, -0.0)]
    cases = (
        (js_dk_number, numbers), (js_dk_total, numbers), (js_dk_array, [(x, w) for x in vectors for w in ([1.0, 2.0], [4.0])]),
        (js_dk_two, numbers), (js_dk_fused, numbers), (js_dk_matrix, [([1.0 2.0 3.0; 4.0 5.0 6.0], 0.5)]),
        (js_dk_entry, [(1.5, 2.0)]), (js_dk_error, [([2.0, 5.0], 1.0), ([2.0, 0.5], 1.0), (Float64[], 1.0)]))
    @testset "case $number" for (number, (kernel, calls)) in enumerate(cases)
        native = prepare(kernel; want = :y)
        source = js_source(kernel; want = :y, name = :f)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "no node on the PATH"
            continue
        end
        @testset "$call" for (call, result) in zip(calls, js_run(source, :f, calls))
            expected = try
                native(call...)
            catch e
                e
            end
            if expected isa Exception
                @test result.error == string(nameof(typeof(expected)))
            else
                @test result.error === nothing && isequal(result.value, expected)
            end
        end
    end
end

end
