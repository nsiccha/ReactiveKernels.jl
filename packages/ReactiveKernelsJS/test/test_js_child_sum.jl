module TestJSChildSum

using ReactiveKernels, ReactiveKernelsJS, Test

const V = Vector{Float64}

# The first default writes to a copy. Both the second default and the
# calling kernel must still read the original x.
@traceable function bump(x, v)
    x[1] = x[1] + v
    sum(x)
end
@kernel default_writes(x::V, s::Float64 = bump(copy(x), 100.0), u::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t, u
end
@kernel keyword_default_writes(x::V; s::Float64 = bump(copy(x), 100.0), u::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t, u
end
@kernel child_default_arm(x::V) = begin
    s::Float64 = x[1] > 0.0 ? sum(default_writes(x)) : 0.0
    t::Float64 = sum(x)
    return s, t
end
@kernel child_keyword_arm(x::V) = begin
    s::Float64 = x[1] > 0.0 ? sum(keyword_default_writes(x)) : 0.0
    t::Float64 = sum(x)
    return s, t
end
@kernel guarded(x::V) = begin
    # Calling the child on the empty input would throw in bump.
    s::Float64 = isempty(x) ? 5.0 : sum(default_writes(x))
end

# Read a helper result in declaration order. Reordering the fields loses x.
ordered(x) = (z = 1e20, a = -1e20, b = x)
@kernel tuple_sums(x::Float64) = begin
    record = sum(ordered(x))
    mixed = sum((x, 1, 0.5))
    lone = sum((x,))
    return record, mixed, lone
end

@testset "js_source sums a child's results only in the selected branch" begin
    calls = [([3.0, 1.0, 2.0],), ([-3.0, 2.0],), ([0.0],), ([2.0],)]
    @testset "$name" for (name, spec, inputs) in (
            (:positional, child_default_arm, calls), (:keyword, child_keyword_arm, calls),
            (:guarded, guarded, [(Float64[],), ([2.0, 3.0],)]),
            (:tuples, tuple_sums, [(-0.0,), (1.0,), (2.0,), (Inf,), (NaN,)]))
        source = js_source(spec)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(spec)
        outcomes = js_run(source, :kernel, inputs)
        @test length(outcomes) == length(inputs)
        for (call, result) in zip(inputs, outcomes)
            @test result.error === nothing
            @test isequal(result.value, native(call...))
        end
    end
end

end
