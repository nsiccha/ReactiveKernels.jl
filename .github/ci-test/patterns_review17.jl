module StoreForms17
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
@traceable row_twice!(w) = begin w[1][1] = 9.0; w[2][1] end
@traceable field_twice!(w) = begin w.a[1] = 9.0; w.b[1] end
@traceable positive(v) = v[v .> 0]
bodies = (
    a1_push_scaled = :(v = copy(x); f = (w, u) -> begin push!(w, 1.0); u[1] end; f(v, 2 .* v)),
    a1_push_twice = :(v = copy(x); f = (w, u) -> begin push!(w, 1.0); maximum(2 .* u) end; f(v, v)),
    a1_slice = :(v = 2 .* x; f = (w, c) -> begin w[1] = 9.0; c[1] end; f(v, v[1:2])),
    a1_named_scaled = :(v = copy(x); f(w, u) = begin push!(w, 1.0); u[1] end; f(v, 2 .* v)),
    a1_named_slice = :(v = 2 .* x; f(w, c) = begin w[1] = 9.0; c[1] end; f(v, v[1:2])),
    a1_helper_slice = :(v = 2 .* x; first_written!(v, v[1:2])),
    a1_helper_scaled = :(v = copy(x); pushed_first!(v, 2 .* v)),
    a1_twice_order = :(v = copy(x); f = (u, w) -> begin w[1] = 9.0; u[1] end; f(v .+ 1.0, v) + v[1]),
    a2_list_twice = :(v = Float64[]; push!(v, x[1]); f = (a, b) -> begin a[1] = 9.0; b[1] end; f(v, v)),
    a2_list_captured = :(v = Float64[]; push!(v, x[1]); f = w -> begin w[1] = 9.0; v[1] end; f(v)),
    a2_array_twice = :(v = copy(x); f = (a, b) -> begin a[1] = 9.0; b[1] end; f(v, v)),
    a2_array_captured = :(v = copy(x); f = w -> begin w[1] = 9.0; v[1] end; f(v)),
    a3_vec = :(M = zeros(2, 2); f = (A, b) -> begin A[1, 1] = 9.0; b[1] end; f(M, vec(M))),
    a3_vec_named = :(M = zeros(2, 2); f(A, b) = begin A[1, 1] = 9.0; b[1] end; f(M, vec(M))),
    a3_reshape = :(M = zeros(2, 2); f = (A, b) -> begin A[1, 1] = 9.0; b[1] end; f(M, reshape(M, 4))),
    a3_adjoint = :(M = zeros(2, 2); f = (A, b) -> begin A[1, 2] = 9.0; b[2, 1] end; f(M, M')),
    a4_views_sort = :(v = copy(x); @views sort!(v[2:3]); v[2]),
    a4_views_outer = :(v = copy(x); @views begin sort!(v[2:3]); end; v[2]),
    a4_maybeview_filter = :(rows = [copy(x), 2 .* x]; @views sort!(rows[1][2:3]); rows[1][2]),
    a9_captured_list = :(v = Float64[]; push!(v, x[1]); g(t) = maximum(2 .* v) + t; g(1.0)),
    a9_captured_arrow = :(v = Float64[]; push!(v, x[1]); g = t -> maximum(2 .* v) + t; g(1.0)),
    a9_captured_add = :(v = Float64[]; push!(v, x[1]); g(t) = sum(v .+ 1.0) + t; g(1.0)),
    a10_and = :(c = x[1:2]; x[1] > 100 && (c[1] = 5.0); c[1] = 7.0; c[1] + x[1]),
    a10_or = :(c = x[1:2]; x[1] < 100 || (c[1] = 5.0); c[1] = 7.0; c[1] + x[1]),
    a10_if = :(c = x[1:2]; if x[1] > 100; c[1] = 5.0; end; c[1] = 7.0; c[1] + x[1]),
    a10_ternary = :(c = x[1:2]; x[1] > 100 ? (c[1] = 5.0) : 0.0; c[1] = 7.0; c[1] + x[1]),
    b11_scaled = :(f = w -> begin w[1] = 0.0; sum(w) end; f(2 .* x)),
    b11_vcat = :(f = w -> begin w[1] = 0.0; sum(w) end; f(vcat(x, x))),
    b11_copy = :(f = w -> begin w[1] = 0.0; sum(w) end; f(copy(x))),
    b11_slice = :(f = w -> begin w[1] = 0.0; sum(w) end; f(x[2:3]) + x[2]),
    b11_input = :(f = w -> begin w[1] = 0.0; sum(w) end; f(view(x, 2:3)) + x[2]),
    b11_named = :(f(w) = begin w[1] = 0.0; sum(w) end; f(2 .* x)),
    b11_grown = :(f = w -> begin push!(w, 1.0); sum(w) end; f(2 .* x)),
    b12_partial = :(f = w -> begin w[1:2] .= 0.0; sum(w) end; v = copy(x); f(v)),
    b12_partial_after = :(f = w -> begin w[1:2] .= 0.0; sum(w) end; v = copy(x); f(v) + v[1]),
    b13_loops = :(k = 6.0; t = [begin s = 0.0; for i in 1:2; for k in 1:3; s += q * i * k; end; end; s end for q in x]; sum(t) + k),
    b13_let_if = :(c = 5.0; t = [begin s = 0.0; if q > 0; let c = 2q; s = c; end; end; s end for q in x]; sum(t) + c),
    b13_generator = :(k = 6.0; t = [begin s = sum(k * q for k in 1:3); s end for q in x]; sum(t) + k),
    b14_buffer = :(buf = 0 .* x; t = [begin fill_buf!(buf, q); sum(buf) end for q in x]; sum(t)),
    b14_buffer_copy = :(buf = copy(x); t = [begin fill_buf!(buf, q); sum(buf) end for q in x]; sum(t) + buf[1]),
    b14_builds_on = :(buf = 0 .* x; t = [begin add_buf!(buf, q); sum(buf) end for q in x]; sum(t) + buf[1]),
    b15_local_call = :(out = Float64[]; add!(t) = push!(out, t); f = w -> begin w[1] = 2.0; add!(sum(w)); nothing end; v = copy(x); f(v); sum(out)),
    b16_sort_helper = :(sort!(positive(x))[1]),
    b16_sort_helper_named = :(v = positive(x); sort!(v); v[1] + x[1]),
    d_loop_shadow = :(k = 6.0; s = 0.0; for k in 1:3; s += k; end; s + 10k),
    d_let_shadow = :(c = 5.0; s = 0.0; for q in 1:2; let c = 2.0q; s += c; end; end; s + 10c),
    d_read_before = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; v[1] + f(v)),
    d_read_before_named = :(v = 2 .* x; f(w) = begin w[1] = 9.0; w[2] end; v[1] + f(v)),
    d_view_argument = :(v = 2 .* x; f = (w, c) -> begin w[1] = 9.0; c[1] end; f(v, view(v, 1:2))),
    d_view_of_list = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); f = (w, c) -> begin w[1] = 9.0; c[1] end; f(v, view(v, 1:2))),
    d_entry_argument = :(rows = [copy(x), 2 .* x]; f = w -> begin w[1] = 9.0; nothing end; f(rows[1]); rows[1][1]),
    d_and_call = :(c = x[1:2]; x[1] > 100 && first_written!(c, x) > 0; c[1] = 7.0; c[1] + x[1]),
    d_and_new = :(c = 1.0; x[1] < 100 && (c = 5.0); c),
    d_and_push = :(v = Float64[]; x[1] < 100 && push!(v, 3.0); x[2] > 100 && push!(v, 4.0); sum(v) + length(v)),
    d_or_throw = :(x[1] < 100 || error("no"); x[1]),
    d_twice_grown = :(v = copy(x); f = (a, b) -> begin push!(a, 1.0); length(b) end; f(v, v) + length(v)),
    d_twice_apart = :(v = copy(x); f = (a, b) -> begin a = 2 .* a; a[1] = 9.0; b[1] end; f(v, v) + v[1]),
    d_captured_loop = :(v = Float64[]; s = 0.0; g(t) = (isempty(v) ? 0.0 : last(v)) + t; for q in x; push!(v, g(q)); end; sum(v)),
    d_function_given = :(out = Float64[]; add!(t) = push!(out, t); twice(h, t) = begin h(t); h(2t); nothing end; twice(add!, x[1]); sum(out) + length(out)),
    d_function_shadow = :(out = Float64[]; add!(t) = push!(out, t); f = w -> begin out = 2.0; w[1] = out; add!(sum(w)); nothing end; v = copy(x); f(v); sum(out)),
    d_keyword = :(v = copy(x); written_keyword!(v; c = 2 .* v)),
    d_views_argument = :(v = 2 .* x; @views first_written!(v, v[1:2])),
    d_ref_copy = :(v = copy(x); f = (w, k) -> begin w[k] = 9.0; k end; s = sum(f.(Ref(v), 1:3)); s + v[1]),
    e_before_helper = :(v = 2 .* x; v[1] + first_written!(v, v)),
    e_before_sum = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; sum(v) - f(v)),
    e_before_dotted = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; sum(v[1:2] .+ f(v))),
    e_lazy_dotted = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; sum((v .+ 1) .+ f(v))),
    e_before_captured = :(out = [1.0, 2.0]; add!(t) = (push!(out, t); t); length(out) + add!(3.0)),
    e_before_push = :(v = copy(x); length(v) + length(push!(v, 1.0))),
    e_update = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; v[1] += f(v); v[1]),
    e_tuple = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; t = (v[1], f(v), v[1]); t[1] + 10t[2] + 100t[3]),
    e_vector = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; t = [v[1], f(v), v[1]]; t[1] + 10t[2] + 100t[3]),
    e_index = :(v = 2 .* x; f = w -> begin w[1] = 2.0; 2 end; v[f(v)] + v[1]),
    e_index_end = :(v = 2 .* x; f = w -> begin w[1] = 2.0; 2 end; M = zeros(3, 3); M[end, f(v)] = 4.0; M[end, f(v)] + v[1]),
    e_compare = :(v = 2 .* x; f = w -> begin w[1] = 9.0; w[2] end; v[1] < f(v) ? 1.0 : 2.0),
    e_assigned = :(k = 2.0; k + (k = 5.0) * k),
    e_view_helper = :(v = 2 .* x; first_written!(v, view(v, 1:2))),
    e_view_helper_copy = :(v = copy(x); first_written!(v, view(v, 1:2)) + v[1]),
    e_vec_helper = :(M = zeros(2, 2); corner_written!(M, vec(M))),
    e_vec_unread = :(M = zeros(2, 2); w = vec(M); corner_written!(M, x) + w[2]),
    e_view_named = :(v = 2 .* x; c = view(v, 1:2); first_written!(v, c) + c[1]),
    e_view_apart = :(v = 2 .* x; f = (w, c) -> begin w[1] = 9.0; c[1] end; f(v, view(v, 2:3))),
    e_rows = :(rows = [copy(x), 2 .* x]; f = (r, c) -> begin r[1][1] = 9.0; c[1] end; f(rows, rows[1])),
    e_rows_helper = :(rows = [copy(x), 2 .* x]; row_written!(rows, rows[1])),
    e_array_helper = :(v = copy(x); first_written!(v, v) + v[1]),
    e_other_name = :(v = 2 .* x; u = v; first_written!(u, v) + v[1]),
    e_list_helper = :(v = Float64[]; push!(v, x[1]); push!(v, x[2]); first_written!(v, v)),
    e_ref_helper = :(v = copy(x); s = sum(entry_set!.(Ref(v), 1:3)); s + v[1]),
    e_ref_scratch = :(b = 0 .* x; f = (w, k) -> begin w .= k; sum(w) end; sum(f.(Ref(b), 1:3))),
    e_ref_carried = :(b = 0 .* x; f = (w, k) -> begin w[1] = w[1] + k; w[1] end; sum(f.(Ref(b), 1:3))),
    e_captured_broadcast = :(v = 2 .* x; f = k -> begin v[k] = 9.0; k end; s = sum(f.(1:3)); s + v[1]),
    e_comprehension = :(v = 2 .* x; f = (w, k) -> begin w[k] = 9.0; k end; s = sum([f(v, k) for k in 1:3]); s + v[1]),
    e_local_scratch = :(g = y -> begin t = zeros(2); t[1] = y; t[1] end; x[1] * g(x[2]) + x[3]),
    held = :(r = copy(x); rows = [r, r]; f = w -> begin w[1][1] = 9.0; w[2][1] end; f(rows)),
                held_helper = :(r = copy(x); rows = [r, r]; row_twice!(rows)),
                held_fill = :(rows = fill(copy(x), 2); row_twice!(rows)),
                held_pushed = :(r = copy(x); rows = Vector{Float64}[]; push!(rows, r); push!(rows, r); row_twice!(rows)),
                held_apart = :(rows = [copy(x), copy(x)]; row_twice!(rows)),
                held_tuple = :(r = copy(x); t = (r, r); row_twice!(t)),
                held_record = :(r = copy(x); st = (; a = r, b = r); field_twice!(st)),
                held_record_arrow = :(r = copy(x); st = (; a = r, b = r); f = w -> begin w.a[1] = 9.0; w.b[1] end; f(st)),
                held_record_view = :(r = 2 .* x; st = (; a = r, b = view(r, 1:2)); field_twice!(st)),
                held_record_vec = :(m = zeros(2, 2); st = (; a = vec(m), b = m); f = w -> begin w.b[1, 1] = 9.0; w.a[1] end; f(st)),
                held_beside = :(r = copy(x); rows = [r, 2 .* x]; row_written!(rows, r)),
                held_beside_pushed = :(r = copy(x); rows = Vector{Float64}[]; push!(rows, r); row_written!(rows, r)),
                held_captured = :(r = copy(x); rows = [r, 2 .* x]; f = w -> begin w[1][1] = 9.0; r[1] end; f(rows)),
                held_dict = :(r = copy(x); d = Dict{Int,Vector{Float64}}(); d[1] = r; d[2] = r; row_twice!(d)),
                held_only_read = :(r = copy(x); rows = [r, r]; f = w -> sum(w[1]) + sum(w[2]); f(rows)),
                held_one_written = :(r = copy(x); rows = [r, r]; f = w -> begin w[1][1] = 9.0; w[1][1] end; f(rows)),
                held_in_loop = :(r = copy(x); rows = [r, r]; s = 0.0; f = w -> begin w[1][1] += 1.0; w[2][1] end; for k in 1:2; s += f(rows); end; s),
    c17_ref = :(v = 2 .* x; f = (w, k) -> begin w[k] = 9.0; k end; sum(f.(Ref(v), 1:3)) + v[1]),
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
        println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " ")  , 170))
    end
end
for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, copy(X)), grad = false, prepare = c.prepared) for c in cases]))
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, copy(X))
    println("VERDICT ", c.name, " ", haskey(got, :value) ? (isapprox(got.value, native) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 160))")
end
end
error("compare the verdicts with main")
