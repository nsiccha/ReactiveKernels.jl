module CppGeneratorAssignmentTests
# Generators and comprehensions whose body assigns a name of the function around
# them, in both C++ runtimes. Julia's closure shares that name, so each step reads
# what the step before it assigned, and the code after the loop reads what the last
# step did. The portable runtime frees each step's arrays, but not that one (snag
# `cpp-portable-gen-e23740d6`).
include("cpp_generator_cases.jl")

@traceable shifted(v, t) = v .+ t

const CASES = [
    # A sum over a generator.                                                       exceptions  portable
    (:sum_new,         :(sum((b = x .* t; b[1] + t) for t in 1:3) + b[1]),          nothing,    nothing),
    (:sum_copy,        :(sum((b = copy(b); b[1] + t) for t in 1:3) + b[1]),         nothing,    nothing),
    (:sum_scaled,      :(sum((b = b .* 2.0; b[1] + t) for t in 1:3) + b[1]),        nothing,    nothing),
    (:sum_updated,     :(sum((b += x; b[1] + t) for t in 1:3) + b[1]),              nothing,    nothing),
    (:sum_once,        :(sum((b = b .* 2.0; b[1]) for t in 1:1) + b[1]),            nothing,    nothing),
    (:sum_empty,       :(sum((b = b .* 2.0; b[1]) for t in 1:0; init = 0.0) + b[1]), nothing,   nothing),
    (:sum_filter,      :(sum(b[1] + t for t in 1:4 if (b = b .+ 1.0; isodd(t))) + b[1]), nothing, nothing),
    (:sum_filtered,    :(sum((b = b .* 2.0; b[1]) for t in 1:4 if isodd(t)) + b[1]), nothing,   nothing),
    (:sum_two,         :(sum((b = b .+ u; b[1] * t) for t in 1:3, u in 1:2) + b[1]), nothing,   nothing),
    (:sum_in_arm,      :(sum((if isodd(t); b = b .+ t; end; b[1]) for t in 1:4) + b[1]), nothing, nothing),
    (:sum_called,      :(sum((b = shifted(b, t); b[1]) for t in 1:3) + b[1]),       nothing,    nothing),
    (:sum_let,         :(sum(let u = 2.0t; b = b .+ u; b[1] end for t in 1:3) + b[1]), nothing, nothing),
    (:sum_written,     :(sum((b = b .+ t; b[1] += 1.0; b[1]) for t in 1:3) + b[1]), nothing,    nothing),
    (:sum_grown,       :(sum((r = b[t]; b = vcat(b, x); r) for t in 1:5) + b[1]),   nothing,    nothing),
    (:sum_matrix,      :(m = x .* x'; sum((m = m .+ t; m[1, 2]) for t in 1:3) + m[2, 1]), nothing, nothing),
    (:sum_dict,        :(d = Dict{Int,Float64}(); sum((d[t] = t * x[1]; d[t]) for t in 1:20) + d[3]), nothing, nothing),
    (:sum_tuple,       :(s = (b, 0.0); sum((s = (s[1] .+ t, s[2] + t); s[1][1]) for t in 1:3) + s[1][1] + s[2]), nothing, nothing),
    (:sum_previous,    :(p = b; sum((p = b; b = b .+ t; b[1] - t * p[1]) for t in 1:3) + p[1] + b[1]), SHARED, nothing),
    (:sum_argument,    :(sum((x = x .* 2.0; x[1] + t) for t in 1:3) + x[1]),        BORROWED,   nothing),
    # A comprehension.
    (:list_copy,       :(sum([(b = copy(b); b[1] + t) for t in 1:3]) + b[1]),       nothing,    nothing),
    (:list_scaled,     :(sum(Float64[(b = b .* 2.0; b[1]) for t in 1:3]) + b[1]),   nothing,    nothing),
    (:list_two,        :(sum([(b = b .+ u; b[1] * t) for t in 1:3, u in 1:2]) + b[1]), nothing, nothing),
    (:list_three,      :(sum([(b = b .+ u; b[1] * t + v) for t in 1:3, u in 1:2, v in 1:2]) + b[1]), nothing, nothing),
    (:list_filtered,   :(sum([(b = b .+ t; b[1]) for t in 1:4 if t > 1]) + b[1]),   nothing,    nothing),
    (:list_arrays,     :(c = [(b = b .+ t; b .* 2.0) for t in 1:3]; sum(c[1]) + sum(c[3]) + b[1]), NESTED, nothing),
    (:list_shared,     :(c = [(b = b .+ t) for t in 1:3]; sum(c[1]) + sum(c[3]) + b[1]), NESTED, nothing),
    # Loops inside one another.
    (:sum_of_sums,     :(sum(sum((b = b .+ u; b[1]) for u in 1:2) * t for t in 1:3) + b[1]), nothing, nothing),
    (:list_of_sums,    :(sum([sum((b = b .+ u; b[1]) for u in 1:2) * t for t in 1:3]) + b[1]), nothing, nothing),
    (:sum_in_loop,     :(s = 0.0; for t in 1:3; s += sum((b = b .+ u; b[1]) for u in 1:2); end; s + b[1]), nothing, nothing),
    (:loop_in_sum,     :(sum((for u in 1:2; b = b .+ u; end; b[1]) for t in 1:3) + b[1]), nothing, nothing),
    (:sum_in_dotted,   :(sum(x .+ sum((b = b .+ t; b[1]) for t in 1:2)) + b[1]),    nothing,    nothing),
    (:sum_in_store,    :(y = copy(x); y[1:2] .= x[1:2] .+ sum((b = b .+ t; b[1]) for t in 1:2); sum(y) + b[1]), nothing, nothing),
    # The sequence is the value that its name held before the first step.
    (:over_itself,     :(sum((b = b .* 2.0; v + b[1]) for v in b) + b[1]),          nothing,    nothing),
    (:over_inner,      :(sum((b = b .* 2.0; v * u) for v in b, u in 1:3) + b[1]),   nothing,    nothing),
    (:over_grown,      :(sum((b = vcat(b, x); v * u) for v in b, u in 1:3) + b[1]), nothing,    nothing),
    (:over_range,      :(r = 1:2; sum((r = 5:9; 1.0 * v * u) for v in r, u in 1:2) + length(r)), nothing, nothing),
    (:over_alias,      :(c = b; sum((b = b .* 2.0; v * u) for v in c, u in 1:3) + b[1] + c[1]), ALIAS, nothing),
    (:over_written,    :(sum((b[2] += 1.0; b = b .* 2.0; v) for v in b) + b[1]),    WRITTEN,    nothing),
    (:list_itself,     :(sum([(b = b .* 2.0; v + b[1]) for v in b]) + b[1]),        nothing,    nothing),
    (:list_inner,      :(sum([(b = b .* 2.0; v * u) for v in b, u in 1:3]) + b[1]), nothing,    nothing),
    (:list_grown,      :(sum([(b = vcat(b, x); v * u) for v in b, u in 1:3]) + b[1]), nothing,  nothing),
    (:list_range,      :(r = 1:2; sum([(r = 5:9; 1.0 * v) for v in r]) + length(r)), nothing,   nothing),
    (:list_view,       :(w = view(x, 1:1); sum([(w = view(x, 2:2); v * u) for v in w, u in 1:3]) + w[1]), nothing, nothing),
    (:list_matrix,     :(m = x .* x'; sum([(m = m .* 2.0; v) for v in m]) + m[1]),  nothing,    nothing),
    # Whether `c` is `x` differs from one step to the next, or does not.
    (:same_sum,        :(c = x; sum((r = c === x ? 1.0 : 0.0; c = copy(x); r) for t in 1:3)), IDENTITY, IDENTITY),
    (:same_filter,     :(c = x; sum((c = copy(x); 1.0) for t in 1:3 if c === x)),   IDENTITY,   IDENTITY),
    (:same_list,       :(c = x; sum([(r = c === x ? 1.0 : 0.0; c = copy(x); r) for t in 1:3])), IDENTITY, IDENTITY),
    (:same_kept,       :(c = x; sum((c === x ? 1.0 : 0.0) for t in 1:3)),           nothing,    nothing),
    # A step may leave `b` holding the input `x`: no later statement writes `b`, in the
    # loop or after it, as a call does not change its inputs (`CONTRIBUTING.md`).
    (:input_sum,       :(sum((b[1] += t; b = x; b[1]) for t in 1:3)),               INPUT,      VIEW),
    (:input_two,       :(sum((b[1] += t; b = x; b[1]) for t in 1:3, u in 1:2)),     INPUT,      VIEW),
    (:input_filter,    :(sum((b[1] += t; b[1]) for t in 1:3 if (b = x; true))),     INPUT,      VIEW),
    (:input_list,      :(sum([(b[1] += t; b = x; b[1]) for t in 1:3])),             INPUT,      VIEW),
    (:input_filtered,  :(sum([(b[1] += t; b = x; b[1]) for t in 1:3 if t > 0])),    INPUT,      INPUT),
    (:input_nested,    :(sum((b[1] += t; sum((b = x; b[1]) for u in 1:2)) for t in 1:3)), INPUT, VIEW),
    (:input_in_loop,   :(s = 0.0; for t in 1:3; b[1] += t; s += sum((b = x; b[1]) for u in 1:2); end; s), INPUT, VIEW),
    (:input_after,     :(s = sum((b = x; b[1]) for t in 1:3); b[1] = 9.0; s + b[1] + x[1]), INPUT, VIEW),
    (:input_after_list, :(s = sum([(b = x; b[1]) for t in 1:3]); b[1] = 9.0; s + b[1] + x[1]), INPUT, VIEW),
    (:input_tuple,     :(s = sum(Tuple((b[1] += q; b = x; b[1]) for q in (1.0, 2.0))); s + b[1]), INPUT, INPUT),
    (:input_after_tuple, :(s = sum(Tuple((b = x; b[1] * q) for q in (1.0, 2.0))); b[1] = 9.0; s + b[1] + x[1]), INPUT, INPUT),
    (:input_read,      :(sum((r = b[1]; b = x; r) for t in 1:3) + b[1]),            nothing,    VIEW),
    (:input_read_list, :(sum([(r = b[1]; b = x; r) for t in 1:3]) + b[1]),          nothing,    VIEW),
]
define_cases(CASES)
# Nothing here assigns a name of the function around it.
@traceable run_unassigned(x) = sum(sum(x .* t) * v for v in x, t in 1:3) + sum([(c = x .* v; c[1]) for v in x])
@kernel unassigned(x::Vector{Float64}) = begin
    y = run_unassigned(x)
end

@testset "C++ generators that assign an outer name" begin
    check_cases(CASES)
end

@testset "C++ generators that assign no outer name keep nothing" begin
    portable = cpp_source(unassigned; want = :y, runtime = :portable)
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*\);", portable)
    @test occursin("const auto& rk_sequence", portable)
    @test !occursin("rk_cpp::copy(rk_", cpp_source(unassigned; want = :y, runtime = :exceptions))
end

end
