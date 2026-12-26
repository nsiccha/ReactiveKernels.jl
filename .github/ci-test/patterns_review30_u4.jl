module R10u4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u4_step!(v, dt) = begin for i in eachindex(v); v[i] += dt * (1 - v[i]); end; v end
@traceable u4_relax(v, n) = begin v = copy(v); for k in 1:n; w = copy(v); for i in 2:length(v)-1; v[i] = 0.5 * (w[i-1] + w[i+1]); end; end; v end
@traceable u4_running(v, k) = begin out = zeros(length(v)); for i in eachindex(v); lo = max(1, i - k + 1); out[i] = sum(v[lo:i]) / (i - lo + 1); end; out end
@traceable u4_insert(v) = begin v = copy(v); for i in 2:length(v); q = v[i]; j = i - 1; while j >= 1 && v[j] > q; v[j+1] = v[j]; j -= 1; end; v[j+1] = q; end; v end
@traceable u4_counts(v, edges) = begin c = zeros(Int, length(edges) + 1); for q in v; k = 1; for e in edges; q > e && (k += 1); end; c[k] += 1; end; c end
@traceable u4_lev(a, b) = begin D = zeros(Int, length(a) + 1, length(b) + 1); for i in axes(D, 1); D[i, 1] = i - 1; end; for j in axes(D, 2); D[1, j] = j - 1; end; for i in 1:length(a), j in 1:length(b); D[i+1, j+1] = min(D[i, j+1] + 1, D[i+1, j] + 1, D[i, j] + (a[i] == b[j] ? 0 : 1)); end; D[end, end] end
@traceable u4_power(A, n) = begin B = [i == j ? 1.0 : 0.0 for i in axes(A, 1), j in axes(A, 2)]; for _ in 1:n; B = B * A; end; B end
@traceable u4_qr(A) = begin n = size(A, 2); Q = copy(A); R = zeros(n, n); for j in 1:n; for i in 1:j-1; R[i, j] = sum(Q[:, i] .* Q[:, j]); Q[:, j] .-= R[i, j] .* Q[:, i]; end; R[j, j] = sqrt(sum(abs2, Q[:, j])); Q[:, j] ./= R[j, j]; end; Q, R end
@traceable u4_split(v, p) = begin a = Float64[]; b = Float64[]; for q in v; p(q) ? push!(a, q) : push!(b, q); end; (a, b) end
@traceable u4_quick(v) = begin length(v) <= 1 && return v; p = v[1]; l = [q for q in v[2:end] if q < p]; r = [q for q in v[2:end] if q >= p]; vcat(u4_quick(l), [p], u4_quick(r)) end
@traceable u4_scale!(v, c) = begin for i in eachindex(v); v[i] *= c; end; nothing end
@traceable u4_norm!(v) = begin u4_scale!(v, 1 / sum(abs, v)); v end
@traceable u4_update(st, q) = begin m = copy(st.m); m[1] += q; (m = m, n = st.n + 1) end
@traceable u4_update!(st, q) = begin st.m[1] += q; st end
@traceable u4_clip!(v, lo) = begin for (i, q) in enumerate(v); if q < lo; v[i] = lo; end; end; v end
@traceable u4_steps(f, v, n) = begin for _ in 1:n; v = f(v); end; v end
@traceable u4_newton(f, d, q) = begin for _ in 1:20; s = f(q) / d(q); q -= s; abs(s) < 1e-12 && break; end; q end
bodies = (
    euler = :(begin v = 2 .* x; tr = Float64[]; for t in 1:4; u4_step!(v, 0.1); push!(tr, v[1]); end; sum(tr) + v[2] end),
    euler2 = :(begin v = 2 .* x; tr = zeros(4, 3); for t in 1:3; v = u4_step!(v, 0.1); tr[:, t] = v; end; sum(tr) + tr[1, 1] end),
    euler3 = :(begin v = 2 .* x; tr = Vector{Float64}[]; for t in 1:3; v = v .+ 0.1 .* (1 .- v); push!(tr, v); end; tr[1][1] + tr[3][2] end),
    euler4 = :(begin v = 2 .* x; tr = Vector{Float64}[]; for t in 1:3; u4_step!(v, 0.1); push!(tr, copy(v)); end; tr[1][1] + tr[3][2] end),
    relax = :(begin v = 2 .* x; w = u4_relax(v, 3); w[2] + 10v[2] end), running = :(sum(u4_running(x, 2))), insert = :(begin v = 2 .* x; w = u4_insert(v); w[1] + 10w[2] + 100v[1] end),
    counts = :(begin c = u4_counts(x, [0.0, 1.0]); c[1] + 10c[2] + 100c[3] end), lev = :(u4_lev([1, 2, 3, 4], [2, 3, 5]) + x[1]),
    power = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; B = u4_power(A, 3); sum(B) + A[1, 1] end),
    qr = :(begin A = [x[i] + (i == j) for i in 1:3, j in 1:3]; Q, R = u4_qr(A); sum(Q) + sum(R) + A[1, 1] end),
    split = :(begin a, b = u4_split(x, q -> q > 1); sum(a) + 10sum(b) + length(a) end), quick = :(begin v = u4_quick(x); v[1] + 10v[2] + 100v[4] end),
    normal = :(begin rows = [2 .* x, 3 .* x]; for r in rows; u4_norm!(r); end; rows[1][1] + 10rows[2][2] end),
    normal2 = :(begin rows = [2 .* x, 3 .* x]; for i in eachindex(rows); rows[i] = u4_norm!(copy(rows[i])); end; rows[1][1] + 10rows[2][2] end),
    normal3 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for j in axes(A, 2); u4_norm!(view(A, :, j)); end; A[1, 1] + 10A[2, 2] end),
    normal4 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for j in axes(A, 2); A[:, j] = u4_norm!(A[:, j]); end; A[1, 1] + 10A[2, 2] end),
    normal5 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for c in eachcol(A); c ./= sum(c); end; A[1, 1] + 10A[2, 2] end),
    states = :(begin st = (m = zeros(2), n = 0); for q in x; st = u4_update(st, q); end; st.m[1] + st.n end), states2 = :(begin st = (m = zeros(2), n = 0); for q in x; u4_update!(st, q); end; st.m[1] + st.n end),
    hist = :(begin st = (m = zeros(2), n = 0); h = [st]; for q in x; st = u4_update(st, q); push!(h, st); end; h[2].m[1] + h[end].m[1] + length(h) end),
    clip = :(begin v = 2 .* x; u4_clip!(v, 1.5); sum(v) end), clip2 = :(begin v = 2 .* x; w = u4_clip!(copy(v), 1.5); sum(w) + 10sum(v) end), clip3 = :(begin s = 0.0; for lo in [0.0, 1.0]; s = 2s + sum(u4_clip!(2 .* x, lo)); end; s end),
    steps = :(begin v = 2 .* x; w = u4_steps(a -> a ./ 2, v, 3); sum(w) + v[1] end), steps2 = :(begin v = 2 .* x; w = u4_steps(a -> u4_step!(a, 0.5), v, 3); sum(w) + v[1] end), steps3 = :(begin v = 2 .* x; w = u4_steps(a -> u4_step!(copy(a), 0.5), v, 3); sum(w) + v[1] end),
    newton = :(u4_newton(q -> q^2 - 2, q -> 2q, 1.0) + x[1]),
    trim = :(begin v = 2 .* x; for k in 1:2; v = v[1:end-1]; v[end] += 1.0; end; sum(v) + length(v) end), trim2 = :(begin v = 2 .* x; while length(v) > 1; w = v[2:end]; w[1] += v[1]; v = w; end; v[1] end),
    pyr = :(begin v = 2 .* x; s = 0.0; while length(v) > 1; v = [v[i] + v[i+1] for i in 1:length(v)-1]; s += v[1]; end; s end),
    ema = :(begin e = x[1]; out = [e]; for q in x[2:end]; e = 0.9e + 0.1q; push!(out, e); end; sum(out) end),
    prefix = :(begin p = [0.0]; for q in x; push!(p, last(p) + q); end; p[end] + p[3] end), stack = :(begin st = [1.0]; s = 0.0; while !isempty(st); q = pop!(st); s += q; q < 8 && (push!(st, 2q); push!(st, 3q)); end; s + x[1] end),
    queue = :(begin qs = [1, 2]; seen = Int[]; i = 1; while i <= length(qs); q = qs[i]; i += 1; q in seen && continue; push!(seen, q); q < 6 && push!(qs, q + 2); end; sum(seen) + x[1] end),
    dictc = :(begin d = Dict{Int,Int}(); for q in x; k = q > 1 ? 1 : 0; d[k] = get(d, k, 0) + 1; end; d[1] + 10d[0] + x[1] end), dictm = :(begin d = Dict{Int,Float64}(); for (i, q) in enumerate(x); d[i] = q; end; for i in 1:4; d[i] *= 2; end; sum(d[i] * i for i in 1:4) end),
    tri = :(begin A = zeros(3, 3); for j in 1:3, i in 1:j; A[i, j] = x[i] * j; end; for i in 1:3; A[i, i] += 1; end; sum(A) + A[1, 3] end), outerl = :(begin v = 2 .* x; for i in 1:2; for q in v; v[i] += 0.1q; end; end; sum(v) end),
    pass = :(begin v = 2 .* x; for i in eachindex(v); for j in eachindex(v); if v[j] < v[i]; v[i], v[j] = v[j], v[i]; end; end; end; v[1] + 10v[2] + 100v[3] end),
    best = :(begin best = 2 .* x; bs = sum(best); for k in 1:4; c = copy(best); c[k] = -c[k]; if sum(c) > bs; best = c; bs = sum(c); end; end; sum(best) + bs end), best2 = :(begin best = 2 .* x; for (k, q) in enumerate(best); c = copy(best); u4_scale!(c, q); if sum(c) > sum(best); best = c; end; end; sum(best) end),
    accum = :(begin tot = zeros(4); for k in 1:3; w = k .* x; u4_scale!(w, 2.0); tot = tot .+ w; end; sum(tot) + tot[1] end), accum2 = :(begin tot = zeros(4); for k in 1:3; tot .+= k .* x; end; tot[1] + tot[2] end), accum3 = :(begin tot = zeros(4); for w in [x, 2 .* x]; tot += w; end; tot[1] + tot[2] end),
    twoarr = :(begin a = 2 .* x; b = zero(a); for i in eachindex(a, b); b[i] = a[i]^2; a[i] = 0.0; end; sum(b) + sum(a) end), swap = :(begin a = 2 .* x; b = 3 .* x; for k in 1:3; a, b = b, a .+ 1; end; sum(a) + 10sum(b) end), swap2 = :(begin cur = 2 .* x; nxt = similar(cur); for k in 1:3; for i in eachindex(cur); nxt[i] = cur[i] + cur[mod1(i + 1, 4)]; end; cur, nxt = nxt, cur; end; sum(cur) + cur[1] end),
    zipw = :(begin v = 2 .* x; w = 3 .* x; for (i, (p, q)) in enumerate(zip(v, w)); v[i] = p * q; end; sum(v) end), nest3 = :(begin s = 0.0; for a in [x, 2 .* x], (i, q) in enumerate(a), r in 1:i; s = 0.5s + q * r; end; s end),
    strs = :(begin s = ""; for q in x; s = s * (q > 1 ? "a" : "b"); end; length(s) + (s == "baba" ? 1.0 : 0.0) + x[1] end), letl = :(begin s = 0.0; for q in x; let y = 2q; y > 1 && (s += y); end; end; s end), dol = :(begin v = 2 .* x; w = map(enumerate(v)) do (i, q); r = q; for k in 1:i; r = 0.5r + k; end; r end; sum(w) end),
    loopmod = :(begin A = [x[i] * j for i in 1:4, j in 1:3]; for i in axes(A, 1); r = A[i, :]; u4_scale!(r, 2.0); A[i, :] = r; end; sum(A) + A[1, 2] end), loopmod2 = :(begin A = [x[i] * j for i in 1:4, j in 1:3]; for (j, c) in enumerate(eachcol(A)); A[1, j] = sum(c); end; sum(A) + A[1, 2] end),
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

runall(bodies, (:P, :D), :r10u4)
end

error("compare the verdicts with main")
