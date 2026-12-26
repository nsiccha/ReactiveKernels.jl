module R7A2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r7b_apply(f, t) = f(t) + 1.0
@traceable r7b_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r7b_grow!(a) = begin push!(a, 3.0); 1.0 end
@traceable r7b_sumf(f, xs) = begin t = 0.0; for q in xs; t += f(q); end; t end
bodies = (
    cap_type = :(begin n = 2; f = t -> sum(fill(n, 2)) * t; n = 2.5; f(x[1]) end),
    cap_type_div = :(begin n = 3; f = t -> n / 2 + t; n = 3.5; f(x[1]) end),
    cap_rebound_then_grow = :(begin v = 2 .* x; f = t -> sum(v) * t; v = [1.0, 2.0]; push!(v, 5.0); f(2.0) end),
    cap_empty = :(begin v = Float64[]; f = t -> length(v) * t + sum(v); push!(v, 4.0); push!(v, 5.0); f(2.0) end),
    cap_empty_dot = :(begin v = Float64[]; f = t -> sum(v .* t); push!(v, 4.0); f(2.0) + 10f(3.0) end),
    cap_branch = :(begin v = copy(x); f = t -> maximum(v .- t); if x[1] > 0; push!(v, 7.0); end; f(2.0) end),
    cap_branch_else = :(begin v = copy(x); f = t -> maximum(2 .* v .- t); if x[1] < 0; push!(v, 7.0); else; pop!(v); end; f(2.0) end),
    cap_loop = :(begin v = copy(x); f = t -> sum(v .- t); s = 0.0; for i in 1:3; s += f(1.0); push!(v, 2.0i); end; s + 10f(0.0) end),
    cap_nested = :(begin v = copy(x); f = t -> sum(v .* t); g = t -> f(t) + length(v); push!(v, 7.0); g(2.0) end),
    cap_nested_given = :(begin v = copy(x); f = t -> sum(v .* t); g = t -> r7b_apply(f, t) + v[end]; push!(v, 7.0); g(2.0) end),
    cap_map = :(begin v = copy(x); f = t -> maximum(v .- t); push!(v, 7.0); sum(map(f, [1.0, 2.0])) end),
    cap_dot = :(begin v = copy(x); f = t -> maximum(v .- t); push!(v, 7.0); sum(f.([1.0, 2.0])) end),
    cap_comp = :(begin v = copy(x); f = t -> maximum(v .- t); push!(v, 7.0); sum([f(t) for t in x]) end),
    cap_sumf = :(begin v = copy(x); f = t -> maximum(v .- t); push!(v, 7.0); sum(f, x) + r7b_sumf(f, x) end),
    cap_foldl = :(begin v = copy(x); f = (a, t) -> a + maximum(v .- t); push!(v, 7.0); foldl(f, x; init = 0.0) end),
    cap_named = :(begin v = copy(x); f(t) = maximum(v .- t); push!(v, 7.0); f(1.0) + f(2.0) end),
    cap_named_kw = :(begin v = copy(x); f(t; k = v[end]) = maximum(v .- t) + k; push!(v, 7.0); f(1.0) end),
    cap_rows = :(begin rows = [2 .* x, 3 .* x]; f = t -> exp(rows[1][1]) + sum(rows[end]) * t; push!(rows, 4 .* x); f(2.0) end),
    cap_rows_exp = :(begin rows = [2 .* x, 3 .* x]; f = t -> sum(exp.(rows[1] .* t)) + length(rows[end]); push!(rows, 4 .* x); f(2.0) end),
    cap_rows_ragged = :(begin rows = [2 .* x, [3.0, 4.0]]; f = t -> sum(exp.(rows[3] .* t)) + length(rows[2]) + 10length(rows); push!(rows, [1.0]); f(2.0) end),
    cap_rows_loop = :(begin rows = [2 .* x, 3 .* x]; f = t -> begin s = 0.0; for r in rows; s += sum(log1p.(abs.(r)) .* t); end; s end; push!(rows, 4 .* x); f(2.0) end),
    cap_mats = :(begin ms = [ones(2, 2)]; f = t -> sum(ms[2] * [t, 1.0]); push!(ms, [x[1] x[2]; x[3] x[4]]); f(2.0) end),
    cap_mats2 = :(begin ms = [ones(2, 2)]; f = t -> sum(ms[2] * [t, 1.0]); push!(ms, [x[1] x[2] x[3]; x[3] x[4] 1.0][:, 1:2]); push!(ms, ones(3, 3)); f(2.0) end),
    cap_mats3 = :(begin ms = [ones(2, 2)]; f = t -> sum(ms[1] * [t, 1.0]); push!(ms, ones(2, 3)); f(2.0) end),
    cap_strings = :(begin ns = ["a", "bc"]; f = t -> length(ns[end]) * t; push!(ns, "defg"); f(2.0) end),
    cap_ints = :(begin v = [1, 2, 3]; f = t -> x[v[end]] * t; push!(v, 4); f(2.0) end),
    cap_ints_div = :(begin v = [1, 2, 3]; f = t -> sum(v .÷ 2) * t + 2^v[end]; push!(v, 5); f(2.0) end),
    cap_bools = :(begin v = [true, false]; f = t -> count(v) * t + sum(x[1:3][v]); push!(v, true); f(2.0) end),
    cap_tuples = :(begin v = [(1, 2.0)]; f = t -> v[end][2] * t + length(v); push!(v, (3, 5.0)); f(2.0) end),
    cap_records = :(begin v = [(; a = 1, b = 2.0)]; f = t -> v[end].b * t + sum(r.a for r in v); push!(v, (; a = 3, b = 5.0)); f(2.0) end),
    cap_dict = :(begin d = Dict(1 => 2.0); f = t -> d[2] * t + length(d); d[2] = 5.0; f(2.0) end),
    cap_pop = :(begin v = copy(x); f = t -> v[end] * t + length(v); pop!(v); f(2.0) end),
    cap_empty2 = :(begin v = copy(x); f = t -> length(v) * t; empty!(v); push!(v, 2.0); f(2.0) end),
    cap_resize = :(begin v = copy(x); f = t -> sum(v) * t; resize!(v, 2); f(2.0) end),
    cap_write_after = :(begin v = copy(x); f = t -> sum(v) * t; push!(v, 1.0); v[1] = 100.0; f(2.0) end),
    cap_write_in = :(begin v = copy(x); f = t -> begin v[1] = t; sum(v) end; push!(v, 1.0); f(50.0) + v[1] end),
    cap_write_in2 = :(begin v = copy(x); f(t) = begin v[1] += t; sum(v) end; push!(v, 1.0); a = f(50.0); b = f(1.0); a + 10b + 100v[1] end),
    cap_nine = :(begin v = copy(x); f = t -> r7b_nine(v) * t; push!(v, 1.0); f(2.0) + 10v[1] end),
    cap_grow_in = :(begin v = copy(x); f = t -> begin push!(v, t); sum(v) end; g = t -> maximum(v) + length(v) + t; a = f(9.0); a + 10g(1.0) end),
    cap_grow_in2 = :(begin v = copy(x); f = t -> r7b_grow!(v) + sum(v) + t; g = t -> length(v) + t; push!(v, 1.0); f(1.0) + 100g(1.0) + 1000length(v) end),
    cap_return = :(begin v = copy(x); f = () -> v; push!(v, 1.0); w = f(); w[1] = 9.0; v[1] + 10w[1] end),
    cap_return2 = :(begin v = copy(x); f = () -> v; w = f(); push!(v, 1.0); length(w) + 10.0length(v) end),
    cap_return3 = :(begin v = copy(x); push!(v, 1.0); f = () -> v; push!(f(), 2.0); length(v) + 0.0 end),
    cap_view = :(begin v = copy(x); f = t -> sum(view(v, 2:length(v))) * t; push!(v, 5.0); f(2.0) end),
    cap_param_same = :(begin v = copy(x); f = w -> begin w[1] = 50.0; sum(v) end; push!(v, 1.0); f(v) end),
    cap_param_same2 = :(begin v = copy(x); f = w -> begin push!(w, 50.0); sum(v) end; push!(v, 1.0); f(v) + 100length(v) end),
    cap_let = :(begin v = copy(x); f = let k = 2.0; t -> maximum(v .* k .- t); end; push!(v, 7.0); f(2.0) end),
    cap_do = :(begin v = copy(x); push!(v, 7.0); f = t -> maximum(v .- t); sum(map(x) do q; f(q) + v[end]; end) end),
    cap_shadow = :(begin v = copy(x); f = v -> maximum(v .* 2); push!(v, 7.0); f([1.0, 2.0]) + sum(v) end),
    cap_tuple_fn = :(begin v = copy(x); fs = (t -> sum(v) * t, t -> length(v) + t); push!(v, 7.0); fs[1](2.0) + 10fs[2](1.0) end),
    cap_record_fn = :(begin v = copy(x); o = (; f = t -> sum(v) * t, v); push!(v, 7.0); o.f(2.0) + length(o.v) end),
    cap_generator = :(begin v = copy(x); f = t -> sum(q * t for q in v); push!(v, 7.0); f(2.0) + sum(f(t) for t in 1:2) end),
    cap_sort = :(begin v = copy(x); f = t -> v[1] * t; push!(v, -7.0); sort!(v); f(2.0) end),
    cap_append = :(begin v = copy(x); f = t -> sum(v .* (1:length(v))) * t; append!(v, x); f(2.0) end),
    cap_two_vecs = :(begin v = copy(x); u = Float64[]; f = t -> sum(v) * t + 10sum(u); for q in v; q > 0 && push!(u, q); end; push!(v, 1.0); f(2.0) end),
    cap_rec = :(begin v = Float64[]; f = n -> begin n == 0 ? 0.0 : n + 1.0; end; for i in 1:3; push!(v, f(i)); end; g = n -> v[n] + f(n); g(2) end),
    cap_index_fn = :(begin ix = Int[]; pick = k -> x[ix[k]]; for i in 1:4; x[i] > 0 && push!(ix, i); end; pick(1) + 10pick(2) end),
    cap_f32 = :(begin v = Float32[0.1, 0.2]; f = t -> v[end] * t; push!(v, 0.3f0); f(2.0) end),
    cap_f32b = :(begin v = Float32[0.1, 0.2]; f = () -> v[end] * v[1]; push!(v, 0.3f0); f() + 0.0 end),
    cap_f32c = :(begin v = Float32[0.1, 0.2]; f = () -> sum(v .* 1.1f0); push!(v, 0.3f0); f() + 0.0 end),
)
# Included in a module that defines V, X, `bodies`, `forms` (subset of (:P,:H,:D)) and PRE (prefix for names)
const RTOL = eltype(X) === Float32 ? 1e-9 : 1e-11
whole(b) = b.head === :block ? b : Expr(:block, b)
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = $(Symbol(eltype(X)))[]), :(push!(h0, 0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
function runall(bodies, forms, pre)
    M = @__MODULE__
    cases = NamedTuple[]
    for form in forms, (n, b) in pairs(bodies)
        name = Symbol(form, :_, n); body = form === :H ? host_only(whole(b)) : whole(b)
        f = Symbol(pre, :f_, name)
        try
            Core.eval(M, :(@traceable $f(x) = $body))
            k = Core.eval(M, :(@kernel $(Symbol(:k, pre, :f_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end))
            t0 = time()
            src = jax_source(k; have = (:s, :x), want = :total, data = form === :D ? () : (:x,))
            time() - t0 > 4 && println("SLOW ", name, " ", time() - t0)
            get(ENV, "SHOWSRC", "") == String(n) && println(src)
            push!(cases, (; name, kernel = k, src, prepared = form !== :D))
        catch err
            println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
        end
    end
    for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, copy(X)), grad = false, prepare = c.prepared) for c in cases]))
        native = try Base.invokelatest(prepare(c.kernel; want = :total), 2.0, copy(X)) catch e; println("VERDICT ", c.name, " NATIVE THROWS ", first(sprint(showerror, e), 150)); continue end
        println("VERDICT ", c.name, " ", haskey(got, :value) ? (got.value isa Number && isapprox(got.value, native; rtol = RTOL) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 260))")
    end
end

runall(bodies, (:H, :P), :r7b)
end

error("compare the verdicts with main")
