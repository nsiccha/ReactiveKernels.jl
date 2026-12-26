module StoreForms25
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
@traceable read_then_called(h, v) = v[1] + h(1)
@traceable read_then_called0(h, v) = v[1] + h()
@traceable call_one(h) = h(1)
@traceable read_then_call_one(h, v) = v[1] + call_one(h)
@traceable cached(d, k) = get!(d, k, 0.0)
@traceable cached_through(d, k) = cached(d, k) + 1.0
@traceable qualified(w) = Base.sum(w)
@traceable started(h, v) = sum(q * q for q in v; init = h(v))
@traceable scaled_max(h, v) = maximum(v .* h(1.0))
@traceable length_and_called(h, v) = length(v) + h(1.0)
@traceable field_called(o, v) = o.f(v)
@traceable named_like(step, v) = v[1] + step(v)
@traceable summed_beside(h, v) = v[1] + sum(h, 1:2)
@traceable summed_within(h, v) = v[1] + sum(t -> h(t), 1:2)
@traceable plus_call(h, s) = s + h(2.0)
@traceable scaled_call(h, v) = maximum(2 .* v .* h(1.0)) + sum(v .+ h(2.0))
@traceable list_of_calls(h, s) = sum([h(1.0), s, h(2.0)]) + h(1.0) + h(2.0) * s
@traceable index_called(k, v) = v[k(1)] + sum(v[k(1):k(3)]) + sum(view(v, k(1):k(3)))
@traceable view_written(k, v) = begin w = view(v, k(1):k(3)); w .= 7.0; w[1] = 3.0; sum(v) end
@traceable record_called(h, s) = begin r = (; a = h(1.0), b = s, s); r.a + r.b + r.s end
@traceable loop_called(k, v) = begin t = 0.0; for i in 1:k(3); t += v[i]; end; z = zeros(k(2)); z[k(2)] = t; sum(z) end
@traceable branch_called(h, s) = (s > 0 ? h(1.0) : s) + (s > 0 && h(1.0) > 0 ? 1.0 : 0.0)
@traceable generator_called(h, v) = sum(t * h(1.0) for t in v) + sum(map(t -> t * h(1.0), v)) + sum([t * h(2.0) for t in v])
@traceable filled_called(h, v) = begin d = Vector{Float64}(undef, 4); d .= v; d[2] = h(d[1]); d[1:2] .*= h(2.0); sum(d) end
@traceable rows_called(h, v) = begin rows = [v, 2 .* v]; rows[1][2] = h(1.0); rows[2][1] += h(rows[1][2]); rows[1][2] + 10rows[2][1] end
@traceable keyword_called(h, v) = sum(v; init = h(1.0)) + round(h(1.234); digits = 1)
@traceable nine_then_second(a) = begin a[1] = 9.0; a[2] end
@traceable moved(k) = begin k[1] = 2; 7.0 end
@traceable moved_index(k) = begin k[1] = 2; 1 end
@traceable started_slice(h, v) = sum(q for q in v[1:2]; init = h(v))
@traceable pi_times(g, x) = pi * g(x[1])
@traceable pi_beside(g, x) = pi * x[1] + g(x[1])
@traceable two_times(g, s) = s * g(1.0)
@traceable pushed_value(g, x) = begin v = copy(x); push!(v, g(x[1])); sum(v) end
@traceable pushed_made(g, x) = begin v = Float64[]; push!(v, g(x[1])); push!(v, g(x[2])); sum(v) + length(v) end
@traceable pushed_given(g, v) = begin push!(v, g(v[1])); sum(v) + length(v) end
@traceable appended_value(g, x) = begin v = copy(x); append!(v, [g(x[1])]); sum(v) end
@traceable inserted_value(g, x) = begin v = copy(x); insert!(v, 2, g(x[1])); v[2] + 10v[3] end
@traceable pushed_loop(g, x) = begin v = copy(x); for q in x; push!(v, g(q)); end; sum(v .* v) end
@traceable own_beside(g, x) = begin v = copy(x); length(v) + sum(v) * g(1.0) end
@traceable own_product(g, x) = begin v = copy(x); maximum(v .* g(1.0)) end
@traceable end_called(g, A) = A[end, g(1)] + 10A[begin, g(2)]
@traceable end_vector(g, v) = v[end - g(1)] + 10v[g(1)]
@traceable chain8(a) = begin b = a + a; c = b + b; d = c + c; e = d + d; f = e + e; g = f + f; h = g + g; i = h + h; !(i > 1.0) ? b : c end
@traceable not_flag(flag, v) = !flag ? v[1] : v[2]
@traceable own_then_pushed(g, x) = begin v = copy(x); m = maximum(v .* g(1.0)); push!(v, m); sum(v) + length(v) end
@traceable ping(d, k) = k == 0 ? get!(d, 1, 0.5) : pong(d, k - 1)
@traceable pong(d, k) = k == 0 ? get!(d, 2, 0.25) : ping(d, k - 1)
@traceable first_two(k) = begin k[1] = 2.0; 7.0 end
@traceable corner_nine(r) = begin r[2][1] = 9.0; r[1][1] end
@traceable swapped(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable stored_then_called(g, x) = begin v = copy(x); rows = [v]; m = maximum(v .* g(1.0)); length(rows[1]) + m end
@traceable own_returned(g, x) = begin v = copy(x); m = maximum(v .* g(1.0)); push!(v, m); v end
@traceable own_in_loops(g, x) = begin v = Float64[]; for q in x; push!(v, q); m = sum(v .* g(q)); m > 1 && push!(v, m); end; if length(v) > 4; append!(v, x); end; sum(v .* v) + length(v) end
@traceable swapped_by(r; by) = begin r[1], r[2] = r[2], r[1]; by end
@traceable swapped_through(r) = begin swapped(r); 7.0 end
@traceable paired(z, b) = sum(p * q for (p, q) in z) + b
@traceable named_elsewhere(g, x) = begin v = copy(x); w = v; m = maximum(w .* g(1.0)); push!(v, m); length(w) + sum(v) end
@traceable factory_unseen(mk, x) = begin v = copy(x); g = mk(v); push!(v, g(1.0)); push!(v, g(1.0)); sum(v) end
@traceable added_all(a, b) = sum(a) + b
bodies = (
    y1_plain = :(begin v = 2 .* x; sum(q for q in v; init = first_nine(v)) end),
    y1_slice = :(begin v = 2 .* x; sum(q for q in v[1:2]; init = first_nine(v)) end),
    y1_scaled = :(begin v = 2 .* x; sum(q for q in 2 .* v; init = first_nine(v)) end),
    y1_filtered = :(begin v = 2 .* x; sum(q for q in v[1:3] if q > 0; init = first_nine(v)) end),
    y1_filtered_plain = :(begin v = 2 .* x; sum(q for q in v if q > 0; init = first_nine(v)) end),
    y1_zip = :(begin v = 2 .* x; sum(p * q for (p, q) in zip(v, 2 .* v); init = first_nine(v)) end),
    y1_zip_plain = :(begin v = 2 .* x; sum(p * q for (p, q) in zip(v, x); init = first_nine(v)) end),
    y1_enumerate = :(begin v = 2 .* x; sum(i * q for (i, q) in enumerate(v); init = first_nine(v)) end),
    y1_enumerate_slice = :(begin v = 2 .* x; sum(i * q for (i, q) in enumerate(v[1:3]); init = first_nine(v)) end),
    y1_two = :(begin v = 2 .* x; sum(p * q for p in v[1:2], q in v; init = first_nine(v)) end),
    y1_nested = :(begin v = 2 .* x; sum(p * q for p in v[1:2] for q in v; init = first_nine(v)) end),
    y1_nested_plain = :(begin v = 2 .* x; sum(p * q for p in v for q in v[1:2]; init = first_nine(v)) end),
    y1_range = :(begin v = 2 .* x; sum(v[i] for i in 1:length(v); init = first_nine(v)) end),
    y1_eachindex = :(begin v = 2 .* x; sum(v[i] for i in eachindex(v); init = first_nine(v)) end),
    y1_maximum = :(begin v = 2 .* x; maximum(q * q for q in v[1:2]; init = first_nine(v)) end),
    y1_local = :(begin v = 2 .* x; h = a -> begin a[1] = 9.0; a[2] end; sum(q for q in v[1:2]; init = h(v)) end),
    y1_unseen = :(begin v = 2 .* x; started_slice(a -> begin a[1] = 9.0; a[2] end, v) end),
    y1_bound = :(begin v = 2 .* x; n = 3; sum(v[i] for i in 1:n; init = (begin n = 2; 1.0 end)) + n end),
    y1_foldl = :(begin v = 2 .* x; foldl(+, q * q for q in v[1:2]; init = first_nine(v)) end),
    y1_positional = :(begin v = 2 .* x; added_all([q for q in v[1:2]], first_nine(v)) end),
    y1_beside = :(begin v = 2 .* x; sum(q for q in v[1:2]) + first_nine(v) end),
    y6_product_then_pushed = :(begin mk = g -> begin v = copy(x); m = maximum(v .* g(1.0)); push!(v, m); sum(v) + length(v) end; mk(q -> 2q) end),
    y6_own_then_pushed = :(own_then_pushed(q -> 2q, x)),
    y5_reset = :(begin rows = [2 .* x, 3 .* x]; old = rows[1]; rows[1][2] += (begin rows[1] = 5 .* x; 7.0 end); old[2] + 10rows[1][2] end),
    y5_reset_end = :(begin rows = [2 .* x, 3 .* x]; old = rows[1]; rows[1][end] = (begin rows[1] = 5 .* x; 7.0 end); old[4] + 10rows[1][4] end),
    y1_eachindex_grown = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); sum(v[i] for i in eachindex(v); init = (begin push!(v, 3.0); 0.0 end)) end),
    y1_length_grown = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); sum(v[i] for i in 1:length(v); init = (begin push!(v, 3.0); 0.0 end)) end),
    y1_zip_enumerate = :(begin v = 2 .* x; sum(i * p * q for (i, (p, q)) in enumerate(zip(v, v[1:3])); init = first_nine(v)) end),
    y1_comprehension_beside = :(begin v = 2 .* x; [q for q in v[1:2]][1] + first_nine(v) end),
    y10_mutual = :(begin d = Dict{Int,Float64}(); length(d) + ping(d, 2) + 10(length(d) + pong(d, 1)) end),
    y4_float_row = :(begin A = zeros(2, 2); k = x ./ x[1]; A[round(Int, k[1]), :] .= first_two(k); A[1, 1] + 10A[2, 1] end),
    y4_float_row_plus = :(begin A = zeros(2, 2); k = x ./ x[1]; A[round(Int, k[1]), :] .+= first_two(k); A[1, 1] + 10A[2, 1] end),
    y4_float_entry = :(begin v = 2 .* x; k = x ./ x[1]; v[round(Int, k[1])] += first_two(k); v[1] + 10v[2] end),
    y4_float_entry_plain = :(begin v = 2 .* x; k = x ./ x[1]; v[round(Int, k[1])] = first_two(k); v[1] + 10v[2] end),
    y4_traced = :(begin A = zeros(2, 2); k = [x[1] + 0.5, 2.0]; A[round(Int, k[1]), :] .= first_two(k); A[1, 1] + 10A[2, 1] end),
    y4_traced_plus = :(begin A = zeros(2, 2); k = [x[1] + 0.5, 2.0]; A[round(Int, k[1]), :] .+= first_two(k); A[1, 1] + 10A[2, 1] end),
    y4_traced_range = :(begin v = 2 .* x; k = [x[1] + 0.5, 2.0]; v[round(Int, k[1]):3] .= first_two(k); v[1] + 10v[2] end),
    y4_range_plus = :(begin v = 2 .* x; k = [1, 2]; v[k[1]:3] .+= moved(k); v[1] + 10v[2] end),
    y4_own_index = :(begin v = [1.0, 2.0, 3.0]; v[round(Int, v[1]):3] .= first_two(v); v[1] + 10v[2] end),
    y5_rows_given = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += corner_nine(rows); rows[1][2] + 10rows[2][1] end),
    y5_rows_swapped = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += swapped(rows); rows[1][2] + 10rows[2][2] end),
    y5_rows_swapped_keyword = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += swapped_by(rows; by = 7.0); rows[1][2] + 10rows[2][2] end),
    y5_rows_swapped_local = :(begin rows = [2 .* x, 3 .* x]; sw = r -> begin r[1] = 5 .* r[2]; 7.0 end; rows[1][2] += sw(rows); rows[1][2] + 10rows[2][2] end),
    y5_rows_through = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += swapped_through(rows); rows[1][2] + 10rows[2][2] end),
    y1_zip_in_a_call = :(begin v = 2 .* x; paired(zip(v, 2 .* v), first_nine(v)) end),
    y1_unused_lazy = :(begin v = 2 .* x; w = 3 .* x; sum(p * q for (p, q) in zip(v, w)) + sum(q for q in v if q > w[1]) end),
    y6_named_elsewhere = :(named_elsewhere(q -> 2q, x)),
    y6_factory_unseen = :(factory_unseen(a -> (t -> length(a) * t), x)),
    y5_rows_entry = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_nine(rows[1]); rows[1][2] + 10rows[1][1] end),
    y5_rows_other = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin rows[2] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    y6_stored_then_called = :(stored_then_called(q -> 2q, x)),
    y6_returned = :(sum(own_returned(q -> 2q, x))),
    y6_loops = :(own_in_loops(q -> 2q, x)),
    y4_row = :(begin A = zeros(2, 2); k = [1, 2]; A[k[1], :] .= moved(k); A[1, 1] + 10A[2, 1] end),
    y4_row_plus = :(begin A = zeros(2, 2); k = [1, 2]; A[k[1], :] .+= moved(k); A[1, 1] + 10A[2, 1] end),
    y4_range = :(begin v = 2 .* x; k = [1, 2]; v[k[1]:3] .= moved(k); v[1] + 10v[2] end),
    y4_entry_plus = :(begin v = 2 .* x; k = [1, 2]; v[k[1]] += moved(k); v[1] + 10v[2] end),
    y4_entry = :(begin v = 2 .* x; k = [1, 2]; v[k[1]] = moved(k); v[1] + 10v[2] end),
    y4_local = :(begin A = zeros(2, 2); k = [1, 2]; h = a -> begin a[1] = 2; 7.0 end; A[k[1], :] .= h(k); A[1, 1] + 10A[2, 1] end),
    y4_other = :(begin A = zeros(2, 2); k = [1, 2]; j = [1, 2]; A[k[1], :] .= moved(j); A[1, 1] + 10A[2, 1] + j[1] end),
    y5_end = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][end] = moved(k); rows[1][4] + 10rows[2][4] end),
    y5_begin = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][begin] = moved(k); rows[1][1] + 10rows[2][1] end),
    y5_end_minus = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][end - 1] = moved(k); rows[1][3] + 10rows[2][3] end),
    y5_number = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][2] = moved(k); rows[1][2] + 10rows[2][2] end),
    y5_inner_end = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[end][k[1]] = moved(k); rows[2][1] + 10rows[2][2] end),
    y5_end_read = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][end - k[1]] = moved(k); rows[1][3] + 10rows[1][2] + 100rows[2][3] + 1000rows[2][2] end),
    y5_index_moves = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[moved_index(k)][end] = k[1]; rows[1][4] + 10rows[2][4] end),
    y5_index_moves_number = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[moved_index(k)][2] = k[1]; rows[1][2] + 10rows[2][2] end),
    y5_end_plus = :(begin rows = [2 .* x, 3 .* x]; k = [1, 2]; rows[k[1]][end] += moved(k); rows[1][4] + 10rows[2][4] end),
    y5_renamed = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[i][end] = (begin i = 2; 7.0 end); rows[1][4] + 10rows[2][4] end),
    y5_renamed_number = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[i][2] = (begin i = 2; 7.0 end); rows[1][2] + 10rows[2][2] end),
    y6_pushed = :(pushed_value(q -> 2q, x)),
    y6_made = :(pushed_made(q -> 2q, x)),
    y6_given = :(begin w = copy(x); pushed_given(q -> 2q, w) + length(w) end),
    y6_appended = :(appended_value(q -> 2q, x)),
    y6_inserted = :(inserted_value(q -> 2q, x)),
    y6_loop = :(pushed_loop(q -> 2q, x)),
    y6_beside = :(own_beside(q -> 2q, x)),
    y6_product = :(own_product(q -> 2q, x)),
    y6_captured = :(begin v = copy(x); g = t -> begin push!(v, t); t end; length(v) + g(1.0) + 10length(v) end),
    y6_factory = :(begin mk = a -> (t -> begin push!(a, t); t end); v = copy(x); g = mk(v); length(v) + g(1.0) + 10length(v) end),
    y7_end = :(begin A = [x[1] x[2]; x[3] x[4]]; end_called(k -> k, A) end),
    y7_vector = :(end_vector(k -> k, x)),
    y8_dict = :(begin ids = [1, 2, 3]; rows = [x, 2 .* x, 3 .* x]; d = Dict(ids[k] => sum(q for q in rows[k]) for k in eachindex(ids)); d[1] + 10d[3] end),
    y8_dict_vector = :(begin ids = [1, 2, 3]; rows = [x, 2 .* x, 3 .* x]; d = Dict(ids[k] => [2q for q in rows[k]] for k in eachindex(ids)); d[1][2] + 10d[3][1] end),
    y8_tuple = :(begin ids = [1, 2, 3]; rows = [x, 2 .* x, 3 .* x]; t = [(ids[k], sum(q for q in rows[k])) for k in 1:3]; t[2][1] + t[3][2] end),
    y9_inner = :(sum([a * b for a in x, b in vcat(x[1:2], [2q for q in x])])),
    y9_sum = :(sum(a * b for a in x, b in vcat(x[1:2], [2q for q in x]))),
    y10_chain = :(chain8(x[1]) + x[2]),
    y10_flag = :(not_flag(x[1] > 1, x) + x[2]),
)
cases = NamedTuple[]
whole(b) = b.head === :block ? b : Expr(:block, b)
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = Float64[]), :(push!(h0, 0.0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
for (name, body) in Any[[(n, whole(b)) for (n, b) in pairs(bodies)]; [(Symbol(:H_, n), host_only(whole(b))) for (n, b) in pairs(bodies)]; [(Symbol(:D_, n), whole(b)) for (n, b) in pairs(bodies)]]
    f = Symbol(:yf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:kyf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
        push!(cases, (; name, kernel = k, src = jax_source(k; have = (:s, :x), want = :total, data = startswith(String(name), "D_") ? () : (:x,)), prepared = !startswith(String(name), "D_")))
    catch err
        println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
    end
end
for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, copy(X)), grad = false, prepare = c.prepared) for c in cases]))
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, copy(X))
    println("VERDICT ", c.name, " ", haskey(got, :value) ? (isapprox(got.value, native; rtol = 1e-11) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 160))")
end
end
error("compare the verdicts with main")
