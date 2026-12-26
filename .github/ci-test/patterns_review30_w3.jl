module R12w3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable w2_call(f, t) = f(t)
@traceable w2_run(f) = f()
@traceable w2_first(g, k) = g[k][1]
@traceable w2_nine!(a) = begin a[1] = 9.0; nothing end
@traceable w2_total(rows) = begin s = 0.0; for r in rows; s = 2s + sum(r); end; s end
bodies = (
    g_rows = :(begin rows = [2 .* x, 3 .* x]; r = w2_run(() -> rows); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    g_rows2 = :(begin rows = [2 .* x, 3 .* x]; r = w2_run(() -> rows); rows[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    g_vec = :(begin v = 2 .* x; r = w2_run(() -> v); r[1] = 9.0; 10v[1] + r[1] end),
    g_vec2 = :(begin v = 2 .* x; r = w2_run(() -> v); v[1] = 9.0; 10v[1] + r[1] end),
    g_grown = :(begin v = copy(x); push!(v, 1.0); r = w2_run(() -> v); r[1] = 9.0; 10v[1] + r[1] end),
    g_grown2 = :(begin v = copy(x); push!(v, 1.0); r = w2_run(() -> v); v[1] = 9.0; 10v[1] + r[1] end),
    g_push = :(begin v = copy(x); push!(v, 1.0); r = w2_run(() -> v); push!(v, 2.0); length(r) + 10length(v) end),
    g_arg = :(begin v = 2 .* x; r = w2_call(q -> q, v); r[1] = 9.0; 10v[1] + r[1] end),
    g_arg2 = :(begin v = 2 .* x; r = w2_call(identity, v); v[1] = 9.0; 10v[1] + r[1] end),
    g_argrows = :(begin rows = [2 .* x, 3 .* x]; r = w2_call(q -> q, rows); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    g_row = :(begin rows = [2 .* x, 3 .* x]; r = w2_call(q -> q[1], rows); r[1] = 9.0; 10rows[1][1] + r[1] end),
    g_view = :(begin v = 2 .* x; r = w2_call(q -> view(q, 1:2), v); r[1] = 9.0; 10v[1] + r[1] end),
    l_copy = :(begin rows = [2 .* x, 3 .* x]; f = () -> rows; r = copy(f()); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    l_copy2 = :(begin rows = [2 .* x, 3 .* x]; f = () -> rows; r = copy(f()); rows[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    l_plain = :(begin rows = [2 .* x, 3 .* x]; r = copy(rows); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    l_vcat = :(begin rows = [2 .* x, 3 .* x]; f = () -> rows; r = vcat(f(), [x]); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    l_slice = :(begin rows = [2 .* x, 3 .* x]; f = () -> rows; r = f()[1:2]; r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    l_vec = :(begin v = 2 .* x; f = () -> v; r = f(); r[1] = 9.0; 10v[1] + r[1] end),
    l_vecw = :(begin v = 2 .* x; f = () -> v; r = view(f(), 1:2); r[1] = 9.0; 10v[1] + r[1] end),
    back_run = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); r = w2_run(() -> rows); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_ragged2 = :(begin rows = [2 .* x, x[1:2]]; push!(rows, 4 .* x); r = w2_run(() -> rows); rows[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    shallow = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = copy(f()); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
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

runall(bodies, (:H, :P), :r12w3)
end

error("compare the verdicts with main")
