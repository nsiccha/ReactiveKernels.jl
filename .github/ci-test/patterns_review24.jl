module StoreForms24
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
bodies = (
    w1_given_together = :(begin v, w = 2 .* x, 3 .* x; b, c = v, x[1]; v[1] = 9.0; b[1] + 10c + w[1] end),
    w1_given_apart = :(begin v = 2 .* x; w = 3 .* x; b, c = v, x[1]; v[1] = 9.0; b[1] + 10c + w[1] end),
    w1_given_read = :(begin v, w = 2 .* x, 3 .* x; v[1] = 9.0; v[1] + 10w[1] end),
    w1_with_a_call = :(begin w = 3 .* x; d, e = w, nine_then_second(w); d[1] + 10e end),
    w1_with_a_call_after = :(begin w = 3 .* x; e, d = nine_then_second(w), w; d[1] + 10e end),
    w1_exchanged = :(begin v = 2 .* x; w = 3 .* x; v, w = w, v; v[2] = 5.0; v[1] + 10v[2] + 100w[1] + 1000w[2] end),
    w1_exchanged_together = :(begin v, w = 2 .* x, 3 .* x; v, w = w, v; v[2] = 5.0; v[1] + 10v[2] + 100w[1] + 1000w[2] end),
    w1_exchanged_alias = :(begin v = 2 .* x; w = 3 .* x; d = w; v, w = w, v; v[2] = 5.0; d[2] + 10w[2] end),
    w1_exchanged_alias_other = :(begin v = 2 .* x; w = 3 .* x; d = v; v, w = w, v; v[2] = 5.0; d[2] + 10w[2] end),
    w1_exchanged_loop = :(begin v = 2 .* x; w = 3 .* x; for i in 1:3; w .= v .+ i; v, w = w, v; end; v[1] + 10w[1] end),
    w1_exchanged_loop_entry = :(begin v = 2 .* x; w = 3 .* x; for i in 1:3; w[1] = v[1] + i; v, w = w, v; end; v[1] + 10w[1] end),
    w1_twice = :(begin v = 2 .* x; b, c = v, v; b[1] = 9.0; c[1] + 10v[1] end),
    w1_three = :(begin v = 2 .* x; a, b, c = 1.0, v, 2.0; b[1] = 9.0; a + c + v[1] end),
    w1_renamed_after = :(begin v = 2 .* x; b, c = v, 1.0; v[1] = 9.0; v = 3 .* x; b[1] + v[1] + c end),
    w1_renamed_exchange = :(begin v = 2 .* x; w = 3 .* x; b, c = v, 1.0; v[1] = 9.0; v, w = w, v; b[1] + v[1] + c end),
    w2_symbol_index = :(begin v = 2 .* x; i = 1; v[i] += (begin i = 2; 9.0 end); v[1] + 10v[2] end),
    w2_symbol_index_dotted = :(begin v = 2 .* x; i = 1; v[i:3] .+= (begin i = 2; 9.0 end); v[1] + 10v[2] end),
    w2_symbol_index_dotted_set = :(begin v = 2 .* x; i = 1; v[i:3] .= (begin i = 2; 9.0 end); v[1] + 10v[2] end),
    w2_two_indices = :(begin A = zeros(3, 3); i = 1; A[i, (i = 2; 1)] += 9.0; A[1, 1] + 10A[2, 1] end),
    w2_nested_index = :(begin r = [2 .* x, 3 .* x]; i = 1; r[i][i] += (begin i = 2; 9.0 end); r[1][1] + 10r[1][2] + 100r[2][1] + 1000r[2][2] end),
    w2_target_renamed = :(begin v = 2 .* x; w = v; v[1] += (begin v = 3 .* x; 9.0 end); w[1] + 10v[1] end),
    w3_written_given = :(begin v = 2 .* x; w(k) = begin v[k] = 9.0; k end; h = w; v[1] + h(1) end),
    w3_popped = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); a = pop!(v); a + length(v) end),
    w3_popped_beside = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); length(v) + pop!(v) end),
    w3_default_beside = :(begin d = Dict{Int,Float64}(); length(d) + get!(d, 1, x[1]) end),
    w4_index_plus = :(begin v = 2 .* x; i = 1; v[i + 1] += (begin i = 3; 9.0 end); v[2] + 10v[4] + 100v[1] end),
    w4_index_plus_dotted = :(begin v = 2 .* x; i = 1; v[(i + 1):3] .+= (begin i = 3; 9.0 end); v[2] + 10v[3] + 100v[1] end),
    w4_index_end = :(begin v = 2 .* x; i = 1; v[(end - i):end] .= (begin i = 3; 9.0 end); v[2] + 10v[3] + 100v[1] end),
    w4_index_matrix = :(begin A = zeros(3, 3); i = 1; A[i, 1:2] .= (begin i = 2; 9.0 end); A[1, 1] + 10A[2, 1] + 100A[1, 2] end),
    w4_index_matrix_symbol = :(begin A = zeros(3, 3); i = 1; j = 2; A[i, j] += (begin i = 2; j = 1; x[2] end); A[1, 2] + 10A[2, 1] + 100A[2, 2] end),
    w4_reduced = :(begin v = 2 .* x; h = a -> begin a[1] = 9.0; a[2] end; foldl(+, q * q for q in v; init = h(v)) end),
    w4_reduced_maximum = :(begin v = 2 .* x; h = a -> begin a[1] = 9.0; a[2] end; maximum(q * q for q in v; init = h(v)) end),
    w4_reduced_positional = :(begin v = 2 .* x; h = a -> begin a[1] = 9.0; a[2] end; g = (a, b) -> sum(a) + b; g([q for q in v], h(v)) end),
    w4_reduced_harmless = :(begin v = 2 .* x; h = a -> a[2] + 1.0; sum(q * q for q in v; init = h(v)) end),
    w4_reduced_two = :(begin v = 2 .* x; h = a -> begin a[1] = 9.0; a[2] end; h(v) + sum(q * q for q in v; init = h(v)) + v[1] end),
)
cases = NamedTuple[]
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = Float64[]), :(push!(h0, 0.0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
for (name, body) in Any[[(n, Expr(:block, b.args...)) for (n, b) in pairs(bodies)]; [(Symbol(:H_, n), host_only(Expr(:block, b.args...))) for (n, b) in pairs(bodies)]; [(Symbol(:D_, n), Expr(:block, b.args...)) for (n, b) in pairs(bodies)]]
    f = Symbol(:wf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:kwf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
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
