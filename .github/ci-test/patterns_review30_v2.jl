module R10v2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
# everyday iterations that keep a previous array, a best one or a buffer
@traceable v2_rhs(u) = begin d = zeros(length(u)); for i in eachindex(u); d[i] = 1.0 - u[i]^2; end; d end
@traceable v2_heun(u, h, n) = begin prev = zeros(length(u)); for k in 1:n; prev = u; k1 = v2_rhs(u); k2 = v2_rhs(u .+ h .* k1); u = u .+ (h / 2) .* (k1 .+ k2); u[1] = 0.0; end; sum(u) + 10sum(prev) end
@traceable v2_bc!(u) = begin u[1] = 0.0; u[end] = 0.0; nothing end
@traceable v2_jacobi(u, n) = begin new = copy(u); for k in 1:n; new = copy(u); for i in 2:length(u)-1; new[i] = 0.5 * (u[i-1] + u[i+1]); end; u = new; v2_bc!(u); end; u end
@traceable v2_normal!(v) = begin n = sqrt(sum(abs2, v)); for i in eachindex(v); v[i] /= n; end; n end
@traceable v2_clip!(v) = begin for i in eachindex(v); v[i] = min(v[i], 1.0); end; v end
bodies = (
    heun = :(begin u = 0.1 .* x; y = v2_heun(u, 0.1, 3); y + 100u[1] end), jacobi = :(begin u = 2 .* x; w = v2_jacobi(u, 3); sum(w) + 10sum(u) end),
    jacobi2 = :(begin u = 2 .* x; new = zeros(4); for k in 1:3; new = copy(u); for i in 2:3; new[i] = 0.5 * (u[i-1] + u[i+1]); end; d = maximum(abs.(new .- u)); u = new; d < 1e-3 && break; u[1] = 0.0; end; sum(u) + 10sum(new) end),
    power = :(begin A = [x[i] * x[j] + (i == j) for i in 1:4, j in 1:4]; v = 2 .* x; w = zeros(4); l = 0.0; for k in 1:5; w = A * v; v = w; l = v2_normal!(v); end; l + sum(w) end),
    power2 = :(begin A = [x[i] * x[j] + (i == j) for i in 1:4, j in 1:4]; v = 2 .* x; w = zeros(4); for k in 1:5; w = A * v; v = w; n = sqrt(sum(abs2, v)); for i in 1:4; v[i] /= n; end; end; sum(v) + 10w[1] end),
    momentum = :(begin p = 2 .* x; m = zeros(4); q = zeros(4); for k in 1:3; g = 2 .* p; m = 0.9 .* m .+ g; q = p .- 0.1 .* m; p = q; p[1] = max(p[1], 0.0); end; sum(p) + 10sum(q) + 100m[1] end),
    best = :(begin v = 2 .* x; best = v; bs = sum(v); for k in 1:4; c = copy(best); c[k] = -c[k]; if sum(c) > bs; best = c; bs = sum(c); end; end; sum(best) + bs + v[1] end),
    best2 = :(begin v = 2 .* x; best = zeros(4); for k in 1:4; v = v .* 0.5; v[k] += 1.0; if sum(v) > sum(best); best = v; end; end; sum(best) + 10sum(v) end),
    best3 = :(begin v = 2 .* x; best = zeros(4); for k in 1:4; v[k] += 1.0; if sum(v) > sum(best); best = copy(v); end; end; sum(best) + 10sum(v) end),
    best4 = :(begin v = 2 .* x; best = v; for k in 1:4; v = v .* 0.5; v[k] += 1.0; if v[k] > best[k]; best = v; end; end; sum(best) + 10sum(v) end),
    buffer = :(begin cur = 2 .* x; nxt = zeros(4); for k in 1:3; for i in 1:4; nxt[i] = cur[i] + cur[mod1(i + 1, 4)]; end; cur, nxt = nxt, cur; end; sum(cur) + 10sum(nxt) + cur[1] end),
    buffer2 = :(begin cur = 2 .* x; nxt = 3 .* x; for k in 1:3; for i in 1:4; nxt[i] = cur[i] + cur[mod1(i + 1, 4)]; end; t = cur; cur = nxt; nxt = t; end; sum(cur) + 10sum(nxt) + cur[1] end),
    buffer3 = :(begin cur = 2 .* x; nxt = similar(cur); k = 0; while k < 3; k += 1; nxt .= cur .+ k; nxt[1] = 0.0; cur, nxt = nxt, cur; end; sum(cur) + 10sum(nxt) end),
    fib = :(begin a = 2 .* x; b = 3 .* x; for k in 1:4; c = a .+ b; a = b; b = c; b[1] = 1.0; end; sum(a) + 10sum(b) end), hist = :(begin v = 2 .* x; h = [v]; for k in 1:3; v = v ./ 2; v[k] += 1.0; push!(h, v); end; sum(h[1]) + 10sum(h[2]) + 100sum(h[4]) end),
    hist2 = :(begin v = 2 .* x; h = Vector{Float64}[]; for k in 1:3; push!(h, copy(v)); v[k] += 1.0; end; sum(h[1]) + 10sum(h[2]) + 100sum(v) end), hist3 = :(begin v = 2 .* x; h = [v]; for k in 1:3; v = copy(v); v[k] += 1.0; push!(h, v); end; sum(h[1]) + 10sum(h[2]) + 100sum(h[4]) end),
    matk = :(begin A = [x[i] * j for i in 1:4, j in 1:4]; P = zeros(4, 4); for k in 1:3; P = A; A = A * 0.5; for i in 1:4; A[i, i] += 1.0; end; end; sum(P) + 10sum(A) end), matc = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; c = zeros(4); for j in 1:2; c = A[:, j]; c[1] = 0.0; A[:, j] = c; end; sum(A) + 10sum(c) end),
    lu = :(begin A = [x[i] * x[j] + 3(i == j) for i in 1:4, j in 1:4]; B = zeros(4, 4); for k in 1:3; B = copy(A); for i in k+1:4; f = A[i, k] / A[k, k]; for j in k:4; B[i, j] = A[i, j] - f * A[k, j]; end; end; A = B; end; sum(A) + A[4, 4] + B[1, 1] end),
    sweep = :(begin v = 2 .* x; old = zeros(4); n = 0; for k in 1:10; old = copy(v); for i in 2:3; v[i] = (v[i-1] + v[i+1]) / 2; end; n = k; maximum(abs.(v .- old)) < 0.1 && break; end; sum(v) + 10sum(old) + n end),
    sweepw = :(begin v = 2 .* x; old = zeros(4); d = 1.0; while d > 0.1; old = v; v = copy(v); for i in 2:3; v[i] = (v[i-1] + v[i+1]) / 2; end; d = maximum(abs.(v .- old)); end; sum(v) + 10sum(old) end),
    clip = :(begin v = 2 .* x; w = zeros(4); for k in 1:3; w = v2_clip!(v .+ 0.1); v = w; v[1] = 0.0; end; sum(v) + 10sum(w) end), clip2 = :(begin v = 2 .* x; w = zeros(4); for k in 1:3; w = v2_clip!(v); v[1] = -1.0; end; sum(v) + 10sum(w) end),
    skip = :(begin v = 2 .* x; w = zeros(4); for k in 1:4; k == 2 && continue; w = v .+ k; v = w; v[k] = 0.0; end; sum(v) + 10sum(w) end), twoloops = :(begin v = 2 .* x; w = zeros(4); for i in 1:4; w[i] = v[i] + 1; end; v = w; for i in 1:4; v[i] *= 2; end; sum(v) + 10sum(w) end),
    outer3 = :(begin v = 2 .* x; w = zeros(4); for i in 1:2, j in 1:2; w = v .+ j; v = w; v[i] += 1.0; end; for i in 1:2; v[i] -= 1.0; w = v; end; sum(v) + 10sum(w) end),
    rowsit = :(begin rows = [2 .* x, 3 .* x]; r = zeros(4); for k in 1:2; r = rows[k] .+ 1; rows[k] = r; r[1] = 0.0; end; sum(rows[1]) + 10sum(rows[2]) + r[1] end), rowsit2 = :(begin rows = [2 .* x, 3 .* x]; r = zeros(4); for k in 1:2; r = rows[k]; r[1] = 0.0; end; sum(rows[1]) + 10sum(rows[2]) + r[1] end),
    floats = :(begin v = zeros(Int, 4); w = v; for k in 1:3; w = v .+ k; v = w; v[k] = 0; end; sum(v) + 10sum(w) + x[1] end), rec = :(begin st = (u = 2 .* x, n = 0); u = zeros(4); for k in 1:3; u = st.u .+ 1; u[k] = 0.0; st = (u = u, n = k); end; sum(st.u) + 10sum(u) + st.n end),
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

runall(bodies, (:H, :P), :r10v2)
end

error("compare the verdicts with main")
