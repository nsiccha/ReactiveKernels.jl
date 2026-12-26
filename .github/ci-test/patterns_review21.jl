module StoreForms21
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
@traceable sorted!(v) = begin sort!(v); nothing end
@traceable longer!(w) = begin push!(w, 1.0); nothing end
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable first_written!(w, c) = begin w[1] = 9.0; c[1] end
@traceable pushed_first!(w, u) = begin push!(w, 1.0); u[1] end
@traceable fill_buf!(b, q) = begin b .= q; nothing end
@traceable add_buf!(b, q) = begin b .+= q; nothing end
@traceable written_keyword!(w; c) = begin w[1] = 9.0; push!(w, 1.0); c[1] end
@traceable corner_written!(A, b) = begin A[1, 1] = 9.0; b[1] end
@traceable row_written!(r, c) = begin r[1][1] = 9.0; c[1] end
@traceable entry_set!(w, k) = begin w[k] = 9.0; k end
@traceable positive(v) = v[v .> 0]
@traceable field_read!(a, s) = begin a[1] = 9.0; s[1][1] end
@traceable first_nine(a) = begin a[1] = 9.0; a[2] end
@traceable keywords_added(t; a, b) = t + a + 0.0 * b
@traceable applied(h, v) = v[1] + h(v)
@traceable applied_after(h, v) = h(v) + v[1]
@traceable grown_with!(g, w, c) = begin push!(w, 1.0); g(maximum(c)) end
@traceable corner_read!(a, B) = begin a[1] = 9.0; B[1, 1] end
@traceable second_read!(a, b) = begin a[1] = 9.0; b[1] end
@traceable keyword_nine(k; w) = begin w[1] = 9.0; k end
@traceable applied_only(h, v) = h(v)
@traceable applied_three(h, v) = v[1] + applied_through2(h, v)
@traceable applied_through2(h, v) = applied_only(h, v)
@traceable applied_rows(h, v) = v[1] + sum(h, [v])
@traceable record_written!(a, s) = begin s[1][1] = 9.0; a[1] end
@traceable record_field!(s) = begin s[1][1] = 9.0; s[2] end
@traceable record_named!(a, s) = begin s.w[1] = 9.0; a[1] end
@traceable keyword_through(k; w) = keyword_nine(k; w = w)
@traceable applied_through(h, v) = v[1] + applied_only(h, v)
@traceable applied_slice(h, v) = begin c = v[1:2]; h(v); c[1] end
@traceable applied_slices(h, v) = (v[1:2] .+ h(v))[1]
@traceable keyword_grown(k; w) = begin push!(w, 1.0); maximum(k) end
@traceable length_grown!(w) = begin push!(w, 1.0); Float64(length(w)) end
bodies = (
    b3_swapped = :(begin v = 2 .* x; w = 3 .* x; v, w = w, v; v[1] = 9.0; w[1] + 10v[1] end),
    b3_two_names = :(begin v = 2 .* x; w = 3 .* x; b, c = v, w; b[1] = 9.0; c[2] = 7.0; v[1] + 10w[2] end),
    b3_from_a_tuple = :(begin v = 2 .* x; t = (v, 1.0); b, c = t; v[1] = 9.0; b[1] + c end),
    b3_entry_of_a_tuple = :(v = 2 .* x; t = (v, 1.0); b = t[1]; v[1] = 9.0; b[1] + v[2]),
    b3_field = :(v = 2 .* x; t = (; a = v, c = 1.0); b = t.a; v[1] = 9.0; b[1] + v[2]),
    b3_field_grown = :(v = copy(x); t = (; a = v, c = 1.0); b = t.a; b[1] = 9.0; t.a[1] + v[1]),
    b3_together = :(begin v = Float64[]; push!(v, x[1]); b, c = v, 1.0; push!(b, 2.0); sum(v) + c end),
    b1_destructured = :(begin v = 2 .* x; b, c = v, x[1]; first_nine(v) + b[1] + c end),
    b1_destructured_store = :(begin v = 2 .* x; b, c = v, x[1]; v[1] = 9.0; b[1] + c end),
    b2_sorted_part = :(sort!(x[x .> 0])[1] + x[1]),
    rows_sum = :(rows = [2 .* x, 3 .* x]; sum(a -> sum(a)^2, rows)),
    rows_sum_literal = :(v = 2 .* x; w = 3 .* x; sum(a -> sum(a)^2, [v, w])),
    rows_count = :(rows = [2 .* x, 3 .* x]; count(a -> sum(a) > 10, rows) + 0.5),
    rows_broadcast = :(rows = [2 .* x, 3 .* x]; f = a -> sum(a)^2; sum(f.(rows))),
    rows_maximum = :(rows = [2 .* x, 3 .* x]; maximum(a -> sum(a)^2, rows)),
    rows_two = :(rows = [2 .* x, 3 .* x]; f = (a, b) -> sum(a) * sum(b); sum(f.(rows, rows))),
    rows_map = :(rows = [2 .* x, 3 .* x]; sum(map(a -> sum(a)^2, rows))),
    rows_comprehension = :(rows = [2 .* x, 3 .* x]; sum([sum(a)^2 for a in rows])),
    rows_generator = :(rows = [2 .* x, 3 .* x]; sum(sum(a)^2 for a in rows)),
    rows_ragged = :(rows = [2 .* x, x[1:2]]; sum(a -> sum(a)^2, rows)),
    rows_named_function = :(rows = [2 .* x, 3 .* x]; f(a) = sum(a)^2; sum(f, rows)),
    rows_of_base = :(rows = [2 .* x, 3 .* x]; sum(sum, rows) + sum(sum.(rows)) + sum(maximum.(rows))),
    r1_and_push = :(v = copy(x); maximum(2 .* v) > 2.5 && push!(v, 1.0); Float64(length(v))),
    r1_and_push_sum = :(v = copy(x); sum(v .* v) > 1.0 && push!(v, 1.0); Float64(length(v))),
    r1_or_push = :(v = copy(x); maximum(2 .* v) > 9.5 || push!(v, 1.0); Float64(length(v))),
    r1_if_push = :(v = copy(x); if maximum(2 .* v) > 2.5; push!(v, 1.0); end; Float64(length(v))),
    r1_if_else = :(v = copy(x); if maximum(2 .* v) > 9.5; v[1] = 0.0; else push!(v, 1.0); end; Float64(length(v))),
    r1_ternary = :(v = copy(x); maximum(2 .* v) > 2.5 ? push!(v, 1.0) : v; Float64(length(v))),
    r1_while = :(v = copy(x); while maximum(2 .* v) + length(v) < 9.5; push!(v, 1.0); end; Float64(length(v))),
    r1_elseif = :(v = copy(x); if v[1] > 5.0; v[1] = 1.0; elseif maximum(2 .* v) > 2.5; push!(v, 1.0); end; Float64(length(v))),
    r1_helper = :(v = copy(x); maximum(2 .* v) > 2.5 && longer!(v); Float64(length(v))),
    r2_break = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); w = copy(x); for q in x; q > 1.0 && (w = v; break); end; maximum(2 .* w)),
    r2_break_if = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); w = copy(x); for q in x; if q > 1.0; w = v; break; end; end; maximum(2 .* w)),
    r2_continue = :(w = Float64[]; for q in x; q > 1.0 && (w = 2 .* x; continue); push!(w, 3.0); end; sum(w)),
    r2_continue_if = :(w = Float64[]; for q in x; if q > 1.0; w = 2 .* x; continue; end; push!(w, 3.0); end; sum(w)),
    r3_tuple = :(v = 2 .* x; field_read!(v, (v, 1.0))),
    r3_tuple_copy = :(v = copy(x); field_read!(v, (v, 1.0))),
    r3_record = :(v = 2 .* x; f = (a, s) -> begin a[1] = 9.0; s.v[1] end; f(v, (; v))),
    r3_record_named = :(v = 2 .* x; st = (; v); f = (a, s) -> begin a[1] = 9.0; s.v[1] end; f(v, st)),
    r3_tuple_named = :(v = 2 .* x; st = (v, 1.0); field_read!(v, st)),
    r3_list_new = :(v = 2 .* x; f = (a, s) -> begin a[1] = 9.0; s[1][1] end; f(v, [v, v])),
    r3_captured = :(v = 2 .* x; st = (v, 1.0); f = a -> begin a[1] = 9.0; st[1][1] end; f(v)),
    r4_record = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; r = (; a = v[1], b = f(v)); r.a),
    r4_record_plain = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; r = (a = v[1], b = f(v)); r.a),
    r4_vcat = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; [v[1]; f(v)][1]),
    r4_hcat = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; [v[1] f(v)][1]),
    r4_matrix = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; M = [v[1] f(v); v[1] 0.0]; M[1, 1] + 10 * M[2, 1]),
    r4_typed = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; Float64[v[1], f(v)][1]),
    r4_typed_vcat = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; Float64[v[1]; f(v)][1]),
    r4_chain = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] < f(v) < 10.0 ? 1.0 : 0.0),
    r4_chain_mid = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; 0.0 < v[1] < f(v) ? 1.0 : 0.0),
    r4_string = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; s = "$(v[1]) $(f(v))"; Float64(length(s))),
    r4_splat = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; max(v[1], (f(v), 1.0)...) + 0.0),
    r4_splat_read = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; +(v[1], (f(v), 1.0)...)),
    r4_and = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] > 0.5 && f(v) > 0.0 ? v[1] : 0.0),
    r4_pair = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; p = v[1] => f(v); p.first),
    r4_range = :(v = 2 .* x; f = a -> begin a[1] = 9.0; 3 end; sum(Int(v[1]):f(v)) + 0.0),
    r4_ternary = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (x[1] > 0.0 ? f(v) : 0.0)),
    r4_block = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (begin t = f(v); t end)),
    r4_let = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (let t = f(v); t end)),
    r4_nested = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + abs(f(v))),
    r4_assigned = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (t = f(v))),
    r4_return = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; return v[1] + f(v)),
    r4_typeassert = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (f(v)::Float64)),
    r4_destructured = :(begin v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; a, b = v[1], f(v); a + 0.0 * b end),
    r4_chain_first = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; f(v) < v[1] < 10.0 ? 1.0 : 0.0),
    r4_chain_lazy = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; b = 5.0 < x[1] < f(v) ? 1.0 : 0.0; b + v[1]),
    r4_chain_four = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; b = 0.0 < v[1] < f(v) < v[1] ? 1.0 : 0.0; b + v[1]),
    r4_slice = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; (v[1:2] .+ f(v))[1]),
    r4_slice_vcat = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; [v[1:2]; f(v)][1]),
    r4_slice_end = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; sum(v[1:end-1] .+ f(v))),
    r4_row = :(M = zeros(2, 2) .+ x[2]; f = A -> begin A[1, 1] = 9.0; A[2, 2] end; sum(M[1, :] .+ f(M))),
    r4_index_end = :(v = 2 .* x; f = a -> begin a[1] = 2.0; 1 end; M = reshape([1.0, 3.0, 2.0, 4.0], 2, 2); M[Int(v[1]), f(v)] + v[1]),
    r4_last_entry = :(v = 2 .* x; f = a -> begin a[end] = 9.0; a[1] end; v[end] + f(v)),
    r4_fused_two = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; sum((v .+ f(v)) .* f(v))),
    r4_fused_scaled = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; sum((v[1:2] .* 2.0 .+ f(v)) .* v[1])),
    r4_fused_function = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; sum(max.(v[1], f(v), v))),
    r1_for = :(v = copy(x); w = copy(x); for q in 2 .* w; q > 2.5 && push!(v, q); end; sum(v)),
    r1_for_slice = :(v = copy(x); for q in v[1:2]; push!(v, q); end; sum(v)),
    r1_condition_call = :(v = copy(x); g = w -> sum(2 .* w); g(v) > 1.0 && push!(v, 1.0); Float64(length(v))),
    r2_plain_break = :(s = 0.0; for q in x; if q < 0.0; break; end; s += q; end; s),
    r2_plain_continue = :(s = 0.0; for q in x; q < 0.0 && continue; s += q; end; s),
    r2_while_break = :(s = 0.0; k = 0; while true; k += 1; k > 3 && break; s += x[k]; end; s),
    r2_break_value = :(w = 2 .* x; for q in x; q > 1.0 && (w = 3 .* x; break); w = w .+ q; end; sum(w)),
    r3_store = :(v = 2 .* x; st = (v, 1.0); v[1] = 9.0; st[1][1]),
    r3_nested = :(v = 2 .* x; f = (a, s) -> begin a[1] = 9.0; s[1][1][1] end; f(v, ((v, 1.0), 2.0))),
    r3_first = :(v = 2 .* x; f = (s, a) -> begin a[1] = 9.0; s[1][1] end; f((v, 1.0), v)),
    r3_written_through = :(v = 2 .* x; f = (a, s) -> begin s[1][1] = 9.0; a[1] end; f(v, (v, 1.0))),
    r3_branch = :(v = 2 .* x; st = x[1] > 0.0 ? (v, 1.0) : (v, 2.0); field_read!(v, st)),
    r7_through = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + applied_only(f, v)),
    r7_through_twice = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_through(f, v)),
    r7_local_through = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; g = (h, w) -> h(w); v[1] + g(f, v)),
    r7_slice_kept = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_slice(f, v)),
    r7_slice_beside = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_slices(f, v)),
    r7_composed = :(v = 2 .* x; v[1] + (abs ∘ first_nine)(v)),
    r8_swap = :(begin v = 2 .* x; v[1], v[2] = v[2], v[1]; v[1] + 10 * v[2] end),
    r8_dotted_index = :(v = 2 .* x; k = [1, 2]; f = a -> begin a[1] = 2; 9.0 end; v[k[1]:2] .= f(k); v[1] + 10 * v[2]),
    r8_update_index = :(v = 2 .* x; k = [1, 2]; f = a -> begin a[1] = 2; 9.0 end; v[k[1]] += f(k); v[1] + 10 * v[2]),
    r8_plain_index = :(v = 2 .* x; k = [1, 2]; f = a -> begin a[1] = 2; 9.0 end; v[k[1]] = f(k); v[1] + 10 * v[2]),
    r8_index_order = :(M = reshape([1.0, 3.0, 2.0, 4.0], 2, 2); k = [1, 2]; f = a -> begin a[1] = 2; 1 end; M[k[1], f(k)] = 7.0; M[1, 1] + 10 * M[2, 1]),
    r8_end = :(v = 2 .* x; f = w -> begin w[2] = 9.0; 1 end; v[end - f(v)] += v[2]; v[3]),
    r9_two_names_captured = :(v = Float64[]; push!(v, x[1]); u = v; f = a -> begin a[1] = 9.0; v[1] end; f(u)),
    r9_two_names_read = :(v = Float64[]; push!(v, x[1]); u = v; f = (a, b) -> a[1] + b[1]; f(u, v)),
    r5_local_keyword = :(v = 2 .* x; f(k; w) = begin w[1] = 9.0; k end; v[1] + f(1.0; w = v)),
    r5_local_keyword_alias = :(v = 2 .* x; b = v; f(k; w) = begin w[1] = 9.0; k end; f(1.0; w = v) + b[1]),
    r7_three = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_three(f, v)),
    r7_rows = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_rows(f, v)),
    r7_through_alias = :(v = 2 .* x; b = v; f = a -> begin a[1] = 9.0; a[2] end; applied_through2(f, v) + b[1]),
    r7_harmless = :(v = 2 .* x; b = v; f = a -> a[1] + a[2]; applied_three(f, v) + b[1]),
    r3_record_written = :(v = 2 .* x; record_written!(v, (v, 1.0))),
    r3_record_alone = :(v = 2 .* x; record_field!((v, 1.0)) + v[1]),
    r3_record_kept = :(v = 2 .* x; s = (v, 1.0); record_field!(s) + v[1] + s[1][1]),
    r3_record_of_named = :(v = 2 .* x; record_named!(v, (; w = v))),
    r3_record_arrow_alone = :(v = 2 .* x; f = s -> begin s[1][1] = 9.0; s[2] end; f((v, 1.0)) + v[1]),
    r3_record_arrow_kept = :(v = 2 .* x; s = (v, 1.0); f = s -> begin s[1][1] = 9.0; s[2] end; f(s) + v[1] + s[1][1]),
    r3_record_arrow_named = :(v = 2 .* x; f = (a, s) -> begin s.w[1] = 9.0; a[1] end; f(v, (; w = v))),
    r3_record_input = :(record_field!((x, 1.0)) + x[1]),
    n_max_three = :(w = copy(x); s = sum(max.(x, 1.0, w)); s + 10 * w[1]),
    n_min_four = :(sum(min.(x, 1.0, 3 .* x, x .+ 0.5)) + min(x[1], x[2], x[3])),
    n_log_two = :(w = x .^ 2 .+ 1.0; s = sum(log.(2.0, w)); s + w[1] + log(2.0, x[4]) + log(2, 8.0)),
    r5_keyword_through = :(v = 2 .* x; b = v; keyword_through(1.0; w = v) + b[1]),
    r5_keyword_short = :(w = 2 .* x; b = w; keyword_nine(1.0; w) + b[1]),
    r5_keyword_alias = :(v = 2 .* x; b = v; keyword_nine(1.0; w = v) + b[1]),
    r5_keyword_slice = :(v = 2 .* x; b = v[1:2]; keyword_nine(1.0; w = v) + b[1]),
    r5_keyword_scaled = :(v = copy(x); keyword_grown(2 .* v; w = v)),
    r15_helper = :(v = copy(x); maximum(2 .* v .* length_grown!(v))),
    r15_fresh_list = :(v = Float64[]; push!(v, x[1]); maximum(v .* length(push!(v, 1.0)))),
    r15_push_push = :(v = copy(x); push!(push!(v, 1.0), 2.0); push!(v, Float64(length(push!(v, 3.0)))); sum(v)),
    r4_getproperty = :(v = 2 .* x; f = a -> begin a[1] = 9.0; (; q = a[2]) end; v[1] + f(v).q),
    r4_getindex = :(v = 2 .* x; f = a -> begin a[1] = 9.0; (a[2], 1.0) end; v[1] + f(v)[1]),
    r4_comprehension = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + sum([f(v) for k in 1:2])),
    r4_generator = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + sum(f(v) for k in 1:2)),
    r5_keywords = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; keywords_added(1.0; a = v[1], b = f(v))),
    r5_keywords_comma = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; keywords_added(1.0, a = v[1], b = f(v))),
    r5_keywords_given = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; keywords_added(v[1]; a = 0.0, b = f(v))),
    r5_keyword_written = :(v = 2 .* x; v[1] + keyword_nine(1.0; w = v)),
    r5_keyword_written_after = :(v = 2 .* x; keyword_nine(1.0; w = v) + v[1]),
    r6_dotted = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1:2] .+= f(v); v[1]),
    r6_dotted_whole = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v .+= f(v); v[1]),
    r6_dotted_set = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1:2] .= v[1] .+ f(v); v[1]),
    r6_dotted_times = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1:2] .*= f(v); v[1]),
    r6_dotted_other = :(v = 2 .* x; w = copy(x); f = a -> begin a[1] = 9.0; a[2] end; w[1:2] .+= f(v); w[1] + v[1]),
    r7_parameter = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied(f, v)),
    r7_parameter_after = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; applied_after(f, v)),
    r7_parameter_named = :(v = 2 .* x; applied(first_nine, v)),
    r7_parameter_reads = :(v = 2 .* x; applied(sum, v)),
    r7_field = :(v = 2 .* x; o = (; f = w -> begin w[1] = 9.0; w[2] end); v[1] + o.f(v)),
    r7_entry = :(v = 2 .* x; o = (w -> begin w[1] = 9.0; w[2] end, 1.0); v[1] + o[1](v)),
    r7_local_parameter = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; g = (h, w) -> w[1] + h(w); g(f, v)),
    r8_index = :(v = 2 .* x; f = w -> begin w[2] = 9.0; 1 end; v[f(v)] = v[2]; v[1]),
    r8_index_update = :(v = 2 .* x; f = w -> begin w[2] = 9.0; 1 end; v[f(v)] += v[2]; v[1]),
    r8_index_both = :(v = 2 .* x; f = w -> begin w[2] = 9.0; 1 end; g = w -> begin w[1] = 5.0; w[2] end; v[f(v)] += g(v); v[1]),
    r8_index_one = :(v = 2 .* x; f = w -> begin w[1] = 9.0; 1 end; v[f(v)] += 1.0; v[1]),
    r9_two_names = :(v = Float64[]; push!(v, x[1]); u = v; f = (a, b) -> begin a[1] = 9.0; b[1] end; f(u, v)),
    r9_two_names_helper = :(v = Float64[]; push!(v, x[1]); u = v; second_read!(u, v)),
    r9_two_names_grown = :(v = Float64[]; push!(v, x[1]); u = v; f = (a, b) -> begin push!(a, 1.0); Float64(length(b)) end; f(u, v)),
    r10_do = :(v = copy(x); grown_with!(v, 2 .* v) do t; t; end),
    r10_do_scaled = :(v = copy(x); grown_with!(v, 2 .* v) do t; 2.0 * t; end),
    r10_arrow = :(v = copy(x); grown_with!(t -> t, v, 2 .* v)),
    r14_reshape = :(v = copy(x); corner_read!(v, reshape(v, 2, 2))),
    r14_reshape_owned = :(v = 2 .* x; corner_read!(v, reshape(v, 2, 2))),
    r14_vec = :(v = 2 .* x; second_read!(v, vec(v))),
    r14_reshape_arrow = :(v = 2 .* x; f = (a, B) -> begin a[1] = 9.0; B[1, 1] end; f(v, reshape(v, 2, 2))),
    r15_bare = :(v = copy(x); maximum(v .* length(push!(v, 1.0)))),
    r15_bare_sum = :(v = copy(x); sum(v) + length(push!(v, 1.0))),
    r15_scaled = :(v = copy(x); maximum(2 .* v .* length(push!(v, 1.0)))),
    s1_ref = :(v = 2 .* x; f = (w, k) -> begin w[k] = 9.0; k end; sum(f.(Ref(v), 1:3)) + v[1]),
    s2_tuple = :(v = 2 .* x; f = (w, k) -> begin w[k] = 9.0; k end; sum(f.((v,), 1:3)) + v[1]),
    s3_pipe = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + (v |> f)),
    s3_foreach = :(v = 2 .* x; f = k -> begin v[k] = 9.0; nothing end; a = v[1]; foreach(f, 1:3); a + v[1]),
    s3_foreach_beside = :(v = 2 .* x; f = k -> begin v[k] = 9.0; nothing end; v[1] + (begin foreach(f, 1:3); 1.0 end)),
    s3_map_beside = :(v = 2 .* x; f = k -> begin v[k] = 9.0; k end; v[1] + sum(map(f, 1:3))),
    s3_sum_beside = :(v = 2 .* x; f = k -> begin v[k] = 9.0; k end; v[1] + sum(f, 1:3)),
)
cases = NamedTuple[]
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = Float64[]), :(push!(h0, 0.0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
for (name, body) in Any[[(n, Expr(:block, b.args...)) for (n, b) in pairs(bodies)]; [(Symbol(:H_, n), host_only(Expr(:block, b.args...))) for (n, b) in pairs(bodies)]; [(Symbol(:D_, n), Expr(:block, b.args...)) for (n, b) in pairs(bodies)]]
    f = Symbol(:sf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:ksf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
        push!(cases, (; name, kernel = k, src = jax_source(k; have = (:s, :x), want = :total, data = startswith(String(name), "D_") ? () : (:x,)), prepared = !startswith(String(name), "D_")))
    catch err
        println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
    end
end
for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, copy(X)), grad = false, prepare = c.prepared) for c in cases]))
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, copy(X))
    println("VERDICT ", c.name, " ", haskey(got, :value) ? (isapprox(got.value, native) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 160))")
end
end
error("compare the verdicts with main")
