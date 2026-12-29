module CppKeywordOrderTests
# In a call with a keyword Julia computes the arguments, and the keywords before the `;`, as they
# are written, then the keywords after it. It reads last what is only a name, a field of one or a
# splat of those. An argument that assigns a name so changes what an earlier one passes.
include("cpp_generator_cases.jl")

@traceable shift(x; by = 0.0) = x + by
@traceable four(x, y; by = 0.0, to = 0.0) = x + 10y + 100by + 1000to
@traceable total(v; by = 0.0) = sum(v) + by
@traceable both(v, y) = sum(v) + 10y
# A write need not be visible in the function's name.
@traceable replacefirst(v, a) = (v[1] = a; 1.0)

const CASES = [
    #                                                                                   exceptions  portable
    (:name,            :(k = 1.0; shift(k; by = (k = x[1]; 10k))),                      nothing,    nothing),
    (:expression,      :(k = 1.0; shift(2k; by = (k = x[1]; 10k))),                     nothing,    nothing),
    (:no_keyword,      :(k = 1.0; four(k, (k = x[1]; 3k))),                             nothing,    nothing),
    (:argument,        :(k = 1.0; four(k, (k = x[1]; 3k); by = 1.0)),                   nothing,    nothing),
    (:keyword_before,  :(k = 1.0; four(by = (k = x[1]; 3k), 2k, k)),                    nothing,    nothing),
    (:keyword_name,    :(k = 1.0; four(to = k, (k = x[1]; 3k), 2.0)),                   nothing,    nothing),
    (:keyword_expression, :(k = 1.0; four(to = 2k, (k = x[1]; 3k), 2.0)),               nothing,    nothing),
    (:two_keywords,    :(k = 1.0; four(1.0, 2.0; by = k, to = (k = x[1]; 3k))),         nothing,    nothing),
    (:both_sides,      :(k = 1.0; four(k, 2.0, to = (k = 3x[1]; k); by = (k = x[1] + k; k))), nothing, nothing),
    (:field,           :(p = (; a = 1.0); shift(p.a; by = (p = (; a = x[1]); 1.0))),    nothing,    nothing),
    (:splat,           :(t = (1.0, 2.0); four(t...; by = (t = (x[1], 3.0); 1.0))),      nothing,    nothing),
    (:splat_values,    :(k = 1.0; four((2k, k)...; by = (k = x[1]; 10k))),              nothing,    nothing),
    (:splat_array,     :(v = [1.0, 2.0]; total((v,)...; by = (v = [x[1], 3.0, 5.0]; 1.0))), nothing, nothing),
    (:splat_no_keyword, :(k = 1.0; four((k,)..., (k = x[1]; 3k))),                  nothing,    nothing),
    (:splat_array_no_keyword, :(v = [1.0, 2.0]; both((v,)..., (v = [x[1], 3.0, 5.0]; 1.0))), nothing,  nothing),
    (:array,           :(v = [1.0, 2.0]; total(v; by = (v = [x[1], 3.0, 5.0]; 1.0))),   nothing,    nothing),
    (:written,         :(v = [1.0, 2.0]; total(v; by = (v[1] = x[1]; 1.0))),            nothing,    nothing),
    (:written_copy,    :(v = [1.0, 2.0]; total(2 .* v; by = (v[1] = x[1]; 1.0))),       nothing,    nothing),
    # With `; init`, the sequences are computed before `init`, and the elements after it.
    (:generator,       :(v = [1.0, 2.0]; sum((2a for a in v); init = (v = [x[1], 3.0, 5.0]; 1.0)) + v[1]), nothing, nothing),
    (:generator_range, :(n = 2; sum((a * x[1] for a in 1:n); init = (n = 4; 1.0)) + n), nothing,    nothing),
    (:generator_write, :(v = [1.0, 2.0]; sum((2a for a in v); init = (v[1] = x[1]; 1.0))), nothing, nothing),
    (:generator_values, :(v = [1.0, 2.0]; sum((3a for a in 2 .* v); init = (v[1] = x[1]; 1.0)) + v[1]), nothing, nothing),
    # The broadcast makes a new array before the write, but iterating over u itself sees the write.
    (:generator_alias_values, :(v = [1.0, 2.0]; u = v; sum((3a for a in 2 .* u); init = (v[1] = x[1]; 1.0)) + v[1]), nothing, nothing),
    (:generator_alias_array, :(v = [1.0, 2.0]; u = v; sum((3a for a in u); init = (v[1] = x[1]; 1.0)) + v[1]), nothing, nothing),
    (:generator_helper, :(v = [1.0, 2.0]; sum((3a for a in 2 .* v); init = replacefirst(v, x[1])) + v[1]), nothing, nothing),
    (:generator_sequence, :(v = [1.0, 2.0]; sum((3a for a in (v[1] = x[1]; v)); init = v[1] + 1.0)), nothing, nothing),
    # Before the generator, a computed keyword runs first. A name is still read later.
    (:generator_first_init, :(v = [1.0, 2.0]; u = v; sum(init = (v[1] = x[1]; 1.0), (3a for a in 2 .* u)) + v[1]), nothing, nothing),
    (:generator_mapped_init, :(v = [1.0, 2.0]; sum(abs, init = (v[1] = x[1]; 1.0), (a*b for a in 2 .* v, b in 1:2)) + v[1]), nothing, nothing),
    (:generator_named_init, :(k = 1.0; v = [1.0, 2.0]; sum(init = k, (3a for a in (k = x[1]; v))) + k), nothing, nothing),
    (:generator_element, :(k = 1.0; v = [1.0, 2.0]; sum((k * a for a in v); init = (k = 3x[1]; 1.0))), nothing, nothing),
    (:generator_filter, :(v = [1.0, 2.0, 3.0]; sum((2a for a in v if a > 1.5); init = (v = [x[1], 3.0, 5.0]; 1.0)) + v[1]), nothing, nothing),
    (:generator_two,   :(v = [1.0, 2.0]; w = [3.0, 4.0]; sum((a * b for a in v, b in w); init = (w = [x[1]]; 1.0)) + w[1]), nothing, nothing),
    (:generator_index, :(v = [1.0, 2.0]; sum((v[i] * i for i in eachindex(v)); init = (v = [x[1], 7.0, 5.0]; 1.0)) + v[1]), nothing, nothing),
    (:generator_function, :(v = [1.0, 2.0]; sum(abs, (3a for a in v); init = (v = [x[1]]; 1.0)) + v[1]), nothing, nothing),
    (:generator_empty_splat, :(sum(()..., (a for a in x); init = 0.0)), nothing, nothing),
    (:generator_maximum, :(v = [1.0, 2.0]; maximum((2a for a in v); init = (v = [x[1], 30.0]; 1.0)) + v[1]), nothing, nothing),
]
define_cases(CASES)
check_cases(CASES)

end
