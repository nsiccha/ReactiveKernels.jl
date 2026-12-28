module CppSteppedRangeTests
# Integer ranges with a step, `length(x):-1:1` and `a:s:b` of run-time values, and
# `promote_type` of known types, in both C++ runtimes (snag
# `export-the-ordin-f7d06329`). The step may have either sign; 0 is Julia's
# `ArgumentError`. Every program is compared with the Julia function itself.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, cpp_library
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

const V = Vector{Float64}

@traceable function reversed_sum(x)
    total = 0.0
    for i in length(x):-1:1
        total += x[i]
    end
    total
end
# The order of the terms is part of these values.
@traceable function in_order(x, a, s, b)
    total = 0.0
    k = 0
    for i in a:s:b
        k += 1
        total = 0.5 * total + x[i] * k
    end
    total
end
@traceable function at_most_six(a, s, b)
    n = 0
    for i in a:s:b
        n += 1
        n > 5 && break
    end
    n
end
@traceable function two_loops(x)
    total = 0.0
    for i in length(x):-2:1, j in 1:2:i
        total = total * 0.9 + x[i] * x[j]
    end
    total
end
@traceable function numbered(x)
    total = 0.0
    for (k, i) in enumerate(length(x):-1:1)
        total += k * x[i]
    end
    total
end
@traceable function parts(a, s, b)
    r = a:s:b
    3 * first(r) + last(r) + 7 * step(r)
end
@traceable collected(x, a, s, b) = sum([x[i] * i for i in a:s:b])
@traceable reversed_gather(x) = sum(x[length(x):-1:1] .* (1:length(x)))
@traceable entry(a, s, b, i) = (a:s:b)[i]
@traceable dotted(a, s, b) = sum((a:s:b) .* 2.0)
@traceable has_none(a, s, b) = isempty(a:s:b)
@traceable passed(a, s, b) = parts_of(a:s:b)
@traceable parts_of(r) = length(r) + 0.5 * last(r)

# `convert(promote_type(Float64, typeof(a)), a)` is the working precision of a helper.
@traceable working_precision(a) = convert(promote_type(Float64, typeof(a)), a)
@traceable common_sum(a, b) = convert(promote_type(typeof(a), typeof(b)), a) + b
# The operand of `typeof` still has its effects and its errors.
@traceable function operand_effects(x, i)
    n = 0
    y = working_precision(begin
        n += 1
        x[i]
    end)
    y + 100 * n
end

@kernel stepped(x::V, a::Int64, s::Int64, b::Int64, i::Int64, f::Float32) = begin
    k_reversed_sum = reversed_sum(x)
    k_in_order = in_order(x, a, s, b)
    k_at_most_six = at_most_six(a, s, b)
    k_two_loops = two_loops(x)
    k_numbered = numbered(x)
    k_parts = parts(a, s, b)
    k_collected = collected(x, a, s, b)
    k_reversed_gather = reversed_gather(x)
    k_entry = entry(a, s, b, i)
    k_dotted = dotted(a, s, b)
    k_has_none = has_none(a, s, b)
    k_passed = passed(a, s, b)
    k_single = working_precision(f)
    k_integer = working_precision(i)
    k_common_sum = common_sum(f, x[1])
    k_operand_effects = operand_effects(x, i)
    k_range = a:s:b
end
const X = [2.0, 3.0, -1.0, 0.25, 7.0]
at(x, a, s, b, i = 1) = (; x, a, s, b, i, f = 1.1f0)
const CASES = [at([2.0, 3.0], 2, -1, 1, 2), at(X, 5, -1, 1), at(X, 1, 1, 5, 5), at(X, 1, 2, 5, 3), at(X, 5, -3, 1, 2),
    at(X, 1, 2, 4, 0), at([1.5], 1, -1, 1), at(X, 3, -7, 3),
    # empty, past the end, a step of 0, and an empty vector
    at(X, 1, -1, 5), at(X, 5, 1, 1), at(X, 5, -1, 0), at(X, 1, 1, 6), at(X, 5, -1, 1, 6), at(X, 1, 0, 5), at(X, 1, 0, 0),
    at(Float64[], 0, -1, 1), at(Float64[], 1, 0, 0)]
# A loop counts its steps, so it ends where `i + s` would pass the last integer.
const M, N = typemax(Int64), typemin(Int64)
const ENDS = [at(X, M - 1, 1, M, 2), at(X, M - 3, 2, M, 2), at(X, N + 1, -1, N), at(X, N + 3, -2, N, 2), at(X, N, M, M, 3),
    at(X, M, N, N), at(X, 0, N, N, 2), at(X, 0, M, M, 2), at(X, N, 2, M)]

@testset "C++ integer ranges with a step, and promote_type" begin
    @test reversed_sum([2.0, 3.0]) == 5.0 && in_order([2.0, 3.0], 2, -1, 1) == 5.5
    @test working_precision(1.5f0) === 1.5 && working_precision(2) === 2.0
    # One loop, however long the vector is, and no array for the range.
    for runtime in (:portable, :exceptions)
        source = cpp_source(stepped; want = :k_reversed_sum, name = :entry, runtime)
        body = source[last(findlast("rk_cpp::stepped", source)):end]
        @test count("for (", body) == 1
        @test !occursin("rk_cpp::uninitialized", body)
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for the compiled checks"
        return
    end
    everywhere = (:k_in_order, :k_at_most_six, :k_parts, :k_entry, :k_has_none)
    all = (everywhere..., :k_reversed_sum, :k_two_loops, :k_numbered, :k_collected, :k_reversed_gather, :k_dotted,
           :k_passed, :k_single, :k_integer, :k_common_sum, :k_operand_effects)
    @testset "$runtime" for runtime in (:exceptions, :portable), (names, cases) in ((all, CASES), (everywhere, ENDS))
        found = cpp_outcomes([name => stepped for name in names], cases; runtime, want = identity)
        @testset "$name" for name in names
            native = prepare(stepped; want = name)
            ports = [v.name for v in ReactiveKernels.plan(stepped; want = name).have]
            @test isequal(found[name], [native_outcome(native, [case[port] for port in ports]) for case in cases])
        end
    end
    # A range that is the result crosses as the vector of its entries.
    @testset "result ($runtime)" for runtime in (:exceptions, :portable)
        source = cpp_source(stepped; have = (:a, :s, :b), want = :k_range, name = :range_result, runtime)
        handle = Libdl.dlopen(cpp_library(source; exceptions = runtime === :exceptions))
        for (a, s, b) in ((5, -2, 0), (1, 3, 10), (3, 1, 2))
            out, n = fill(-9, 8), Ref(-1)
            f = Libdl.dlsym(handle, :range_result)
            if runtime === :portable
                @test ccall(f, Cint, (Int64, Int64, Int64, Ptr{Int64}, Int64, Ref{Int64}), a, s, b, out, 8, n) == 0
            else
                n[] = ccall(f, Int64, (Int64, Int64, Int64, Ptr{Int64}, Int64), a, s, b, out, 8)
            end
            @test out[1:n[]] == collect(a:s:b)
        end
        Libdl.dlclose(handle)
    end
end

end
