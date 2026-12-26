module StoreForms22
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
bodies = (
    t1_nested_update = :(rows = [2 .* x, 3 .* x]; k = [1, 2]; g = a -> begin a[1] = 2; 9.0 end; rows[k[1]][2] += g(k); rows[1][2] + 10rows[2][2]),
    t1_nested_index = :(rows = [2 .* x, 3 .* x]; k = [1, 2]; g = a -> begin a[1] = 2; 1 end; rows[k[1]][g(k)] = 7.0; rows[1][1] + 10rows[2][1]),
    t1_nested_dotted = :(rows = [2 .* x, 3 .* x]; k = [1, 2]; g = a -> begin a[1] = 2; 9.0 end; rows[k[1]][1:2] .+= g(k); rows[1][2] + 10rows[2][2]),
    t1_nested_plain = :(rows = [2 .* x, 3 .* x]; k = [1, 2]; g = a -> begin a[1] = 2; 9.0 end; rows[k[1]][2] = g(k); rows[1][2] + 10rows[2][2]),
    t1_dict_update = :(d = Dict{Int,Float64}(); d[1] = 1.0; d[2] = 2.0; k = [1, 2]; g = a -> begin a[1] = 2; 9.0 end; d[k[1]] += g(k); d[1] + 10d[2]),
    t1_symbol_index = :(v = 2 .* x; i = 1; v[i] += (begin i = 2; 9.0 end); v[1] + 10v[2]),
    t2_through = :(v = 2 .* x; f1(k) = begin v[k] = 9.0; k end; g(k) = f1(k) + 1; v[1] + g(1)),
    t2_through_arrow = :(v = 2 .* x; f1 = k -> begin v[k] = 9.0; k end; g = k -> f1(k) + 1; v[1] + g(1)),
    t2_through_three = :(v = 2 .* x; f1(k) = begin v[k] = 9.0; k end; g(k) = f1(k) + 1; h(k) = g(k); v[1] + h(1)),
    t2_grown = :(out = Float64[]; add!(t) = push!(out, t); g(t) = begin add!(t); t end; length(out) + g(1.0)),
    t2_local_argument = :(v = 2 .* x; f1(w) = begin w[1] = 9.0; 1.0 end; g() = f1(v); v[1] + g()),
    t3_literal = :(v = 2 .* x; w(k) = begin v[k] = 9.0; k end; read_then_called(w, v)),
    t3_literal_arrow = :(v = 2 .* x; w = k -> begin v[k] = 9.0; k end; read_then_called(w, v)),
    t3_nothing = :(v = 2 .* x; w() = begin v[1] = 9.0; 1.0 end; read_then_called0(w, v)),
    t3_one = :(v = 2 .* x; w = k -> begin v[k] = 9.0; k end; read_then_call_one(w, v)),
    t3_field = :(v = 2 .* x; w = k -> begin v[k] = 9.0; k end; o = (; w); v[1] + o.w(1)),
    t3_fix = :(v = 2 .* x; p = Base.Fix1(entry_set!, v); v[1] + p(1)),
    t3_local = :(v = 2 .* x; w = k -> begin v[k] = 9.0; k end; v[1] + w(1)),
    t4_get = :(d = Dict{Int,Float64}(); g = k -> get!(d, k, x[k]); length(d) + g(1)),
    t4_get_named = :(d = Dict{Int,Float64}(); g(k) = get!(d, k, x[k]); length(d) + g(1)),
    t4_cached = :(d = Dict{Int,Float64}(); length(d) + cached(d, 1)),
    t4_cached_through = :(d = Dict{Int,Float64}(); length(d) + cached_through(d, 1)),
    t4_delete = :(d = Dict{Int,Float64}(); d[1] = 2.0; g(k) = begin delete!(d, k); 1.0 end; length(d) + g(1)),
    t4_pop = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); g() = pop!(v); length(v) + g()),
    t4_helper_pop = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); g(w) = pop!(w); length(v) + g(v)),
    t5_captured = :(v = copy(x); add!(t) = begin push!(v, t); 2 end; maximum(v .* add!(1.0))),
    t5_captured_sum = :(v = copy(x); add!(t) = begin push!(v, t); 2.0 end; sum(v .* add!(1.0))),
    t5_captured_plus = :(v = copy(x); add!(t) = begin push!(v, t); 2 end; sum(v .+ add!(1.0))),
    t5_captured_arrow = :(v = copy(x); add = t -> begin push!(v, t); 2 end; sum(v .* add(1.0))),
    t5_captured_through = :(v = copy(x); add!(t) = begin push!(v, t); 2 end; more(t) = add!(t); sum(v .* more(1.0))),
    t5_given = :(v = copy(x); add!(t) = begin push!(v, t); 2 end; scaled_max(add!, v)),
    t5_given_length = :(v = copy(x); add!(t) = begin push!(v, t); 2 end; length_and_called(add!, v)),
    t5_list = :(v = Float64[]; push!(v, x[1]); add!(t) = begin push!(v, t); 2 end; sum(v .* add!(1.0))),
    t6_shadowed = :(v = 2 .* x; o = (; step = a -> begin a[1] = 9.0; a[2] end); step = o.step; v[1] + step(v)),
    t6_shadowed_alias = :(v = 2 .* x; b = v; o = (; step = a -> begin a[1] = 9.0; a[2] end); step = o.step; step(v) + b[1]),
    t6_shadowed_arrow = :(v = 2 .* x; step = a -> begin a[1] = 9.0; a[2] end; v[1] + step(v)),
    t6_shadowed_length = :(v = 2 .* x; b = v; length = a -> begin a[1] = 9.0; a[2] end; length(v) + b[1]),
    t6_shadowed_parameter = :(v = 2 .* x; g = (sum, w) -> w[1] + sum(w); g(a -> begin a[1] = 9.0; a[2] end, v)),
    t8_qualified = :(s = x[1]; s + Base.sum(x)),
    t8_qualified_list = :(s = x[1]; v = 2 .* x; w = [s, Base.sum(v), Base.maximum(v)]; sum(w) + s),
    t8_field = :(s = x[1]; o = (; f = w -> w[1]); s + o.f(x)),
    t8_arrow = :(s = x[1]; s + (w -> w[1])(x)),
    t8_helper = :(v = 2 .* x; sum(v .+ qualified(v))),
    t8_index = :(v = 2 .* x; k = 1; v[k] + v[Base.length(v)]),
    t8_store = :(v = 2 .* x; k = 1; v[k] += Base.sum(v); v[1]),
    t9_nested_do = :(sum(map(x) do t; sum(map(x) do q; q * t end) end)),
    t9_nested_three = :(sum(map(x) do t; sum(map(x) do q; sum(map(x) do r; q * t + r end) end) end)),
    t9_do_written = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1] + sum(map(1:2) do k; k * 1.0 end) + f(v)),
    t10_field_name = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; st = (; b = 3.0, c = 1.0); r = (; st.b, c = f(v)); r.b + 10r.c),
    t10_field_read = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; st = (; b = v, c = 1.0); r = (; q = st.b[1], c = f(v)); r.q + 10r.c),
    t11_generator = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; started(f, v)),
    t11_generator_harmless = :(v = 2 .* x; f = a -> a[2]; started(f, v)),
    t12_view = :(v = 2 .* x; n = 1; f = a -> begin a[1] = 9.0; 3 end; w = view(v, (n + 1):f(v)); w[1] = 7.0; v[2] + 10v[1]),
    t12_index = :(v = 2 .* x; n = 1; f = a -> begin a[2] = 9.0; 3 end; sum(v[(n + 1):f(v)]) + v[1]),
    t12_store = :(v = 2 .* x; n = 1; f = a -> begin a[1] = 9.0; 3 end; v[(n + 1):f(v)] .= 7.0; sum(v)),
    t12_end = :(v = 2 .* x; f = a -> begin a[1] = 9.0; 1 end; sum(v[f(v):(end - 1)]) + sum(v[(end - 2):(f(v) + 2)])),
    t13_tuple_assigned = :(s = x[1]; s + (begin s, t = 3.0, 4.0; s end)),
    t13_assigned = :(s = x[1]; s + (begin s = 3.0; s end)),
    t14_log = :(y = x[4]; log(2f0, y) + sum(log.(2f0, x .^ 2 .+ 1.0)) + log(2, 3) + log(10.0, 5)),
    t15_type = :(s = x[1]; v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; w = convert(Vector{Float64}, v); w[1] + f(copy(v)) + s),
    t15_power = :(v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; v[1]^2 + f(v)^2 + v[1]^2),
    t15_nested_calls = :(v = 2 .* x; f = a -> begin a[1] += 1.0; a[1] end; ((v[1] + f(v)) * v[1] + (f(v) - v[1])) * (v[1] + f(v) * (v[1] - f(v)))),
)
cases = NamedTuple[]
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = Float64[]), :(push!(h0, 0.0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
for (name, body) in Any[[(n, Expr(:block, b.args...)) for (n, b) in pairs(bodies)]; [(Symbol(:H_, n), host_only(Expr(:block, b.args...))) for (n, b) in pairs(bodies)]; [(Symbol(:D_, n), Expr(:block, b.args...)) for (n, b) in pairs(bodies)]]
    f = Symbol(:tf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:ktf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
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
