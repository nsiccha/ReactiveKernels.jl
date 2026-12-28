module CppGeneratorVariableTests
# Generators, comprehensions and loops around them whose body, filter or range assigns
# the variable of one of them, in both C++ runtimes. The variable is an argument of
# Julia's closure, so a step has it for itself.
include("cpp_generator_cases.jl")

const CASES = [
    # A body that assigns its own variable, which is each step's own.
    (:own_array,       :(bs = [x .* 2.0, x .* 3.0]; sum((b = b .* 2.0; b[1]) for b in bs) + bs[1][1]), NESTED, nothing),
    (:own_array_list,  :(bs = [x .* 2.0, x .* 3.0]; sum([(b = b .* 2.0; b[1]) for b in bs]) + bs[1][1]), NESTED, nothing),
    (:own_number,      :(sum((v = v * 2.0; v) for v in x) + x[1]),                  nothing,    nothing),
    (:own_number_list, :(sum([(v = v * 2.0; v) for v in x]) + x[1]),                nothing,    nothing),
    (:own_index,       :(sum((i = 3 - i; x[i] * i) for i in 1:2)),                  nothing,    nothing),
    (:own_index_list,  :(sum([(i = 3 - i; x[i] * i) for i in 1:2])),                nothing,    nothing),
    (:own_two,         :(sum((i = i + j; 1.0 * i * j) for i in 1:3, j in 1:2)),     nothing,    nothing),
    (:own_two_list,    :(sum([(j = i + j; 1.0 * i * j) for i in 1:3, j in 1:2])),   nothing,    nothing),
    (:own_filter,      :(sum((v = v * 2.0; v) for v in x if (v = v + 1.0; v > 2.0))), nothing,  nothing),
    (:own_filter_list, :(sum([(v = v * 2.0; v) for v in x if (v = v + 1.0; v > 2.0)])), nothing, nothing),
    (:own_pair,        :(sum([(a = a * 2.0; a + c) for (a, c) in zip(x, b)])),      nothing,    nothing),
    (:own_tuple,       :(sum(Tuple((q = q * 2.0; q * x[1]) for q in (1.0, 2.0)))),  nothing,    nothing),
    (:own_shadow,      :(sum((b = b * 2.0; b) for b in b) + b[1]),                  nothing,    nothing),
    (:own_shadow_list, :(sum([(b = b * 2.0; b) for b in b]) + b[1]),                nothing,    nothing),
    (:own_stored,      :(bs = [x .* 2.0, x .* 3.0]; s = sum((b[1] = 5.0; b = b .* 2.0; b[1]) for b in bs); s + bs[1][1]), NESTED, INPUT),
    (:own_pushed,      :(bs = [x .* 2.0, x .* 3.0]; s = sum((push!(b, 1.0); 1.0 * length(b)) for b in bs); s + length(bs[1])), NESTED, PUSHED),
    # With nested clauses each element has every clause's variable of its own, and a
    # filter shares those of the clauses before its own.
    (:own_inner,       :(sum([(u = u + 1; v * u) for v in x for u in 1:2])),        nothing,    nothing),
    (:own_outer,       :(sum([(v = v + 1.0; v * u) for v in x for u in 1:2])),      nothing,    nothing),
    (:own_middle,      :(sum([(u = u + w; v * u) for v in x for u in 1:2 for w in 1:2])), nothing, nothing),
    (:outer_filter,    :(sum([v * u for v in x for u in 1:2 if (v = v + 1.0; true)])), nothing, nothing),
    (:outer_both,      :(sum([(v = v + 1.0; v * u) for v in x for u in 1:2 if (v = v + 10.0; true)])), nothing, nothing),
    (:own_range,       :(sum([v * u for v in x for u in (v = v + 1.0; 1:2)])),      nothing,    nothing),
    # The variable of a `for` loop, which a generator in its body assigns.
    (:loop_sum,        :(s = 0.0; for v in x; s += sum((v = v + 1.0; v * u) for u in 1:2) + v; end; s), nothing, nothing),
    (:loop_list,       :(s = 0.0; for v in x; s += sum([(v = v + 1.0; v * u) for u in 1:2]) + v; end; s), nothing, nothing),
    (:loop_filter,     :(s = 0.0; for v in x; s += sum(v * u for u in 1:2 if (v = v + 1.0; true)) + v; end; s), nothing, nothing),
    (:loop_two,        :(s = 0.0; for v in x, u in 1:2; s += sum((v = v + 1.0; v * t) for t in 1:2) * u; end; s), nothing, nothing),
    (:loop_range,      :(s = 0.0; for v in x; for u in (v = v + 1.0; 1:2); s += v * u; end; end; s), nothing, nothing),
    (:loop_index,      :(s = 0.0; for i in 1:2; s += sum((i = 3 - i; x[i]) for u in 1:3) + i; end; s), nothing, nothing),
    # A range and the body both assign the variable of a loop around them.
    (:loop_left,       :(s = 0.0; for v in x, u in (v = v + 1.0; 1:2); v += 1.0; s += v * u; end; s), nothing, nothing),
    (:loop_left_three, :(s = 0.0; for v in x, u in (v = v + 1.0; 1:2), w in (v = v * 2.0; 1:2); v += u; s += v * w; end; s), nothing, nothing),
    (:loop_left_break, :(s = 0.0; for v in x, u in (v = v + 1.0; 1:3); v += u; v > 5.5 && break; s += v; end; s), nothing, nothing),
    (:loop_break,      :(s = 0.0; for v in x, u in 1:3; v * u > 5.5 && break; s += v * u; end; s), nothing, nothing),
    (:loop_break_or,   :(s = 0.0; for v in x, u in 1:3; v * u < 5.5 || (s = -s; break); s += v * u; end; s), nothing, nothing),
    (:loop_left_end,   :(s = 0.0; for v in x, u in 1:(v = v + 1.0; 2); v += 1.0; s += v * u; end; s), nothing, nothing),
    (:loop_left_pair,  :(s = 0.0; for (a, c) in zip(x, b), u in (a = a + c; 1:2); a += u; s += a * c; end; s), nothing, nothing),
    (:loop_left_index, :(s = 0.0; for i in 1:2, u in (i = 3 - i; 1:2); s += x[i] * u; i = 1; s += x[i]; end; s), nothing, nothing),
    (:loop_array,      :(bs = [x .* 2.0, x .* 3.0]; s = 0.0; for b in bs; s += sum((b = b .* 2.0; b[1]) for u in 1:2) + b[1]; end; s), NESTED, nothing),
]
define_cases(CASES)

@testset "C++ generators that assign a loop variable" begin
    check_cases(CASES)
end

end
