module R8A6
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8f_bad(q) = q > 100
@traceable r8f_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8f_put!(a, q) = begin a[1] = q; a[2] end
@traceable r8f_two!(a, b, q) = begin a[1] = q; b[2] = q; a[2] + b[1] end
@traceable r8f_step!(st, h) = begin st.p .-= h .* st.q; st.q .+= h .* st.p; sum(abs2, st.p) end
@traceable r8f_kw!(a; to = 1.0, from = 0.0) = begin a[1] = to - from; a[2] end
@traceable r8f_fill!(f, out, xs) = begin for i in eachindex(xs); out[i] = f(xs[i]); end; out end
@traceable r8f_integrate(f, a, b, n) = begin h = (b - a) / n; s = (f(a) + f(b)) / 2; for i in 1:n-1; s += f(a + i * h); end; s * h end
@traceable r8f_bisect(f, lo, hi) = begin for _ in 1:20; mid = (lo + hi) / 2; if f(lo) * f(mid) <= 0; hi = mid; else; lo = mid; end; end; (lo + hi) / 2 end
@traceable r8f_count!(c, q) = begin c[q > 1 ? 1 : 2] += 1; c end
chain(n, op, last) = foldr((i, r) -> Expr(op, :(r8f_bad(x[1] + $i)), r), 1:n; init = last)
conds(n, last) = foldr((i, r) -> Expr(:&&, :(x[1] < $i), r), 1:n; init = last)
deepcall(n) = foldl((e, i) -> :(r8f_put!(v, $e)), 1:n; init = :(x[2]))
elseifs(n) = Expr(:if, :(r8f_bad(x[1])), 1.0, foldr((i, r) -> Expr(:elseif, :(r8f_bad(x[1] + $i)), Float64(i), r), 1:n; init = 0.5))
terns(n) = foldr((i, r) -> Expr(:if, :(r8f_bad(x[1] + $i)), Float64(i), r), 1:n; init = 0.5)
bodies = (
    or4 = :(begin s = 1.0; if $(chain(4, :||, false)); s = 2.0; end; s end),
    or8 = :(begin s = 1.0; if $(chain(8, :||, false)); s = 2.0; end; s end),
    or11 = :(begin s = 1.0; if $(chain(11, :||, false)); s = 2.0; end; s end),
    and8 = :(begin n = 1.0; $(conds(8, :(n += 1))); n end),
    and11 = :(begin n = 1.0; $(conds(11, :(n += 1))); n end),
    elseif12 = :(begin s = $(elseifs(12)); s end),
    tern12 = :(begin s = $(terns(12)); s end),
    calls12 = :(begin v = copy(x); a = $(deepcall(12)); a + v[1] end),
    sum60 = :(begin v = copy(x); a = $(foldl((e, i) -> :($e + r8f_put!(v, $i)), 1:60; init = :(v[1]))); a + v[1] end),
    # everyday functions of functions
    fills = :(begin out = zeros(4); r8f_fill!(q -> 2q, out, x); sum(out .* (1:4)) end),
    fills2 = :(begin k = x[2]; out = zeros(4); r8f_fill!(out, x) do q; q > 0 ? q * k : 0.0; end; sum(out .* (1:4)) end),
    integrate = :(begin a = x[2]; r8f_integrate(t -> exp(-a * t^2), 0.0, 1.0, 8) end),
    integrate2 = :(begin r8f_integrate(t -> r8f_integrate(u -> t * u, 0.0, t, 4), 0.0, 1.0, 4) + x[1] end),
    bisect = :(r8f_bisect(z -> z^3 - x[4], 0.0, 3.0)),
    counts = :(begin c = [0, 0]; for q in x; r8f_count!(c, q); end; c[1] + 10c[2] + x[1] end),
    leap = :(begin st = (; q = copy(x), p = ones(4)); e = 0.0; for _ in 1:3; e += r8f_step!(st, 0.1); end; e + st.q[1] end),
    keyword = :(begin v = copy(x); a = r8f_kw!(v; to = v[2], from = v[1]); a + v[1] end),
    keyword2 = :(begin v = copy(x); a = v[1] + r8f_kw!(v; from = 2.0) * v[1]; a end),
    two = :(begin v, w = copy(x), copy(x); a = r8f_two!(v, w, sum(v)); a + v[1] + 10w[2] end),
    two_nested = :(begin v, w = copy(x), copy(x); a = r8f_two!(v, w, r8f_nine!(v)); a + v[1] + 10w[2] end),
    argument_later = :(begin v = copy(x); a = r8f_put!(v, v[2] * 2) + r8f_put!(v, v[1]); a + v[1] end),
    argument_renamed = :(begin v = copy(x); u = v; a = r8f_put!(v, (v = 5 .* x; 2.0)); a + u[1] + 10v[1] end),
    argument_loop = :(begin v = copy(x); a = r8f_put!(v, (s = 0.0; for q in v; s += q; end; s)); a + v[1] end),
    argument_scoped = :(begin v = copy(x); a = r8f_put!(v, (let v = 2.0; v^2; end)); a + v[1] end),
    argument_scoped2 = :(begin v = copy(x); a = r8f_put!(v, sum(v^2 for v in x)); a + v[1] end),
    argument_scoped3 = :(begin v = copy(x); q = 3.0; a = r8f_put!(v, (q = 4.0; q + 1)); a + v[1] + q end),
    generator_scope = :(begin q = 5.0; s = sum(q * p for p in x for q in 1:2); s + q end),
    generator_filter = :(begin q = 5.0; s = sum(q for q in x if q > 0); s + q end),
    generator_kw = :(begin v = copy(x); s = sum(q for q in v; init = r8f_nine!(v)); s + v[1] end),
    generator_kw2 = :(begin v = copy(x); s = maximum(q for q in v if q > 0; init = 0.0); s + v[1] end),
    generator_two = :(begin v = copy(x); s = sum(q * w for (q, w) in zip(v, 2 .* v)); s + v[1] end),
    comp_nested = :(begin A = [sum(x[i] * x[j] for k in 1:2) for i in 1:4, j in 1:4]; sum(A) + A[1, 2] end),
    dotted_store = :(begin A = zeros(4, 2); for j in 1:2; A[:, j] .= x .* j; end; A[1:2, 1] .+= A[1:2, 2]; sum(A) + A[1, 1] end),
    dotted_rows = :(begin rows = [copy(x), 2 .* x]; for r in rows; r .+= 1; end; rows[1][1] + 10rows[2][1] end),
    dotted_rows2 = :(begin rows = [copy(x), 2 .* x]; rows[1] .= rows[2] .+ rows[1]; rows[1][1] + 10rows[2][1] end),
    dotted_rows3 = :(begin rows = [copy(x), 2 .* x]; i = 1; rows[i] .+= sum(rows[2]); rows[1][1] + 10rows[2][1] end),
    dotted_rows4 = :(begin rows = [copy(x), 2 .* x]; i, j = 1, 2; rows[i] .= (rows[j] = 5 .* x; 7.0); rows[1][1] + 10rows[2][1] end),
    accum = :(begin s = 0.0; c = 0.0; for q in x; y = q - c; t = s + y; c = (t - s) - y; s = t; end; s + 1e10c end),
    matmul = :(begin A = [x[1] x[2]; x[3] x[4]]; B = copy(A); C = zeros(2, 2); for i in 1:2, j in 1:2, k in 1:2; C[i, j] += A[i, k] * B[k, j]; end; C[1, 2] + 10C[2, 1] end),
    chol = :(begin A = [4.0 x[1]; x[1] 3.0]; L = zeros(2, 2); for j in 1:2; s = A[j, j]; for k in 1:j-1; s -= L[j, k]^2; end; L[j, j] = sqrt(s); for i in j+1:2; t = A[i, j]; for k in 1:j-1; t -= L[i, k] * L[j, k]; end; L[i, j] = t / L[j, j]; end; end; L[2, 1] + 10L[2, 2] end),
    interp = :(begin g = sort(x); q = 1.0; k = searchsortedlast(g, q); t = (q - g[k]) / (g[k+1] - g[k]); (1 - t) * g[k] + t * g[k+1] end),
    warshall = :(begin D = [0.0 x[1] 9.0; 9.0 0.0 x[2]; x[4] 9.0 0.0]; for k in 1:3, i in 1:3, j in 1:3; D[i, j] = min(D[i, j], D[i, k] + D[k, j]); end; sum(D) end),
    sliding = :(begin best = -Inf; for i in 1:length(x)-1; w = @view x[i:i+1]; best = max(best, sum(w)); end; best end),
    rk4 = :(begin f(y, t) = -y .+ t; y = copy(x); h = 0.1; for i in 0:2; t = i * h; k1 = f(y, t); k2 = f(y .+ h / 2 .* k1, t + h / 2); k3 = f(y .+ h / 2 .* k2, t + h / 2); k4 = f(y .+ h .* k3, t + h); y = y .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4); end; sum(y) end),
    heat = :(begin u = copy(x); for _ in 1:3; new = copy(u); for i in 2:3; new[i] = u[i] + 0.1 * (u[i-1] - 2u[i] + u[i+1]); end; u = new; end; sum(u .* (1:4)) end),
    heat2 = :(begin u, new = copy(x), copy(x); for _ in 1:3; for i in 2:3; new[i] = u[i] + 0.1 * (u[i-1] - 2u[i] + u[i+1]); end; u, new = new, u; end; sum(u .* (1:4)) end),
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

runall(bodies, (:H, :P, :D), :r8f)
end

error("compare the verdicts with main")
