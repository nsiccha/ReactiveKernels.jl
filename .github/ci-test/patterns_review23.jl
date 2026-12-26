module StoreForms23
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
bodies = (
    u1_field_called = :(v = 2 .* x; o = (; f = a -> begin a[1] = 9.0; a[2] end); v[1] + field_called(o, v)),
    u1_named_like = :(v = 2 .* x; named_like(a -> begin a[1] = 9.0; a[2] end, v)),
    u1_summed_beside = :(v = 2 .* x; summed_beside(k -> begin v[k] = 9.0; k end, v)),
    u1_summed_within = :(v = 2 .* x; summed_within(k -> begin v[k] = 9.0; k end, v)),
    u2_plain_symbol_index = :(v = 2 .* x; i = 1; v[i] = (begin i = 2; 9.0 end); v[1] + 10v[2]),
    u2_target_renamed = :(v = 2 .* x; w = v; v[1] += (begin v = 3 .* x; 9.0 end); w[1] + 10v[1]),
    u2_target_renamed_plain = :(v = 2 .* x; w = v; v[1] = (begin v = 3 .* x; 9.0 end); w[1] + 10v[1]),
    u2_three_levels = :(r = [[2 .* x, 3 .* x], [4 .* x, 5 .* x]]; k = [1, 2]; g = a -> begin a[1] = 2; 1 end; r[k[1]][g(k)][k[1]] = 7.0; r[1][1][2] + 10r[2][1][2]),
    u2_dict_of_vectors = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); d[2] = 2 .* x; k = [1, 2]; g = a -> begin a[1] = 2; 9.0 end; d[k[1]][2] += g(k); d[1][2] + 10d[2][2]),
    u3_plus = :(plus_call(t -> 2t, x[1])),
    u3_scaled = :(scaled_call(t -> 2t, copy(x))),
    u3_list = :(list_of_calls(t -> 2t, x[1])),
    u3_index = :(index_called(k -> k, 2 .* x)),
    u3_view = :(view_written(k -> k, 2 .* x)),
    u3_record = :(record_called(t -> 2t, x[1])),
    u3_loop = :(loop_called(k -> k, 2 .* x)),
    u3_branch = :(branch_called(t -> 2t, x[1])),
    u3_generator = :(generator_called(t -> 2t, copy(x))),
    u3_filled = :(filled_called(t -> 2t, x)),
    u3_rows = :(rows_called(t -> 2t, 2 .* x)),
    u3_keyword = :(keyword_called(t -> 2t, x)),
    u4_field_plus = :(s = x[1]; o = (; f = t -> 2t); s + o.f(2.0) + sum(x .* o.f(1.0)) + sum([o.f(s), s])),
    u4_field_index = :(v = 2 .* x; o = (; k = i -> i); v[o.k(2)] + sum(v[o.k(1):o.k(3)]) + sum(view(v, o.k(1):o.k(3)))),
    u4_field_view = :(v = 2 .* x; o = (; k = i -> i); w = view(v, o.k(1):o.k(3)); w .= 7.0; sum(v)),
    u4_composed = :(s = x[1]; f = abs ∘ sin; g = Base.Fix1(+, 2.0); s + f(s) + g(s) + sum(f.(x)) + sum(map(g, x))),
    u4_recursive = :(f(n) = n <= 1 ? 1.0 : n * f(n - 1); x[1] + f(4)),
    u4_two_recursive = :(v = 2 .* x; f(n) = n <= 1 ? 1.0 : g(n - 1); g(n) = begin v[1] = 9.0; n * f(n) end; v[1] + f(3)),
    u5_own_array_popped = :(g(t) = begin w = copy(x); pop!(w); w[1] + t end; x[1] + g(1.0) + sum(x)),
    u5_own_dict = :(g(t) = begin d = Dict{Int,Float64}(); get!(d, 1, t); d[1] end; x[1] + g(1.0) + sum(x)),
    u5_own_list = :(g(t) = begin w = Float64[]; push!(w, t); push!(w, 2t); pop!(w) + length(w) end; x[1] + g(1.0) + sum(x .* g(2.0))),
)
cases = NamedTuple[]
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = Float64[]), :(push!(h0, 0.0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
for (name, body) in Any[[(n, Expr(:block, b.args...)) for (n, b) in pairs(bodies)]; [(Symbol(:H_, n), host_only(Expr(:block, b.args...))) for (n, b) in pairs(bodies)]; [(Symbol(:D_, n), Expr(:block, b.args...)) for (n, b) in pairs(bodies)]]
    f = Symbol(:uf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:kuf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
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
