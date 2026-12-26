module R8A1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8a_center!(v) = begin m = sum(v) / length(v); for i in eachindex(v); v[i] -= m; end; v end
@traceable r8a_cumul(v) = begin out = similar(v); s = 0.0; for i in eachindex(v); s += v[i]; out[i] = s; end; out end
@traceable r8a_outer!(A, v) = begin for j in axes(A, 2), i in axes(A, 1); A[i, j] = v[i] * j; end; nothing end
@traceable r8a_pos(v) = begin out = Float64[]; for q in v; q > 0 && push!(out, q); end; out end
@traceable r8a_default(v, w) = begin if length(w) == 0; w = copy(v); end; w[1] += 1.0; w end
@traceable r8a_clip(v, hi) = begin for i in eachindex(v); if v[i] > hi; v = copy(v); v[i] = hi; end; end; sum(v) end
@traceable r8a_relu(v) = begin v = copy(v); for i in eachindex(v); v[i] < 0 && (v[i] = 0.0); end; v end
@traceable r8a_smooth(v, n) = begin for _ in 1:n; w = copy(v); for i in 2:length(v)-1; w[i] = (v[i-1] + v[i] + v[i+1]) / 3; end; v = w; end; v end
@traceable r8a_split(v) = begin lo, hi = Float64[], Float64[]; for q in v; q < 1 ? push!(lo, q) : push!(hi, q); end; lo, hi end
@traceable r8a_stats(v) = (; mean = sum(v) / length(v), low = minimum(v), sorted = sort(v))
@traceable r8a_scale!(v, a = 2.0; b = 1.0) = begin v .= a .* v .+ b; v end
@traceable r8a_bubble!(v) = begin n = length(v); for i in 1:n, j in 1:n-i; if v[j] > v[j+1]; v[j], v[j+1] = v[j+1], v[j]; end; end; v end
@traceable r8a_apply(f, v) = begin out = zeros(length(v)); for i in eachindex(v); out[i] = f(v[i]); end; out end
@traceable r8a_gauss(A, b) = begin A = copy(A); b = copy(b); n = length(b); for k in 1:n-1, i in k+1:n; m = A[i, k] / A[k, k]; for j in k:n; A[i, j] -= m * A[k, j]; end; b[i] -= m * b[k]; end; z = zeros(n); for i in n:-1:1; s = b[i]; for j in i+1:n; s -= A[i, j] * z[j]; end; z[i] = s / A[i, i]; end; z end
@traceable r8a_push2!(v, a) = begin push!(v, a); push!(v, 2a); length(v) end
@traceable r8a_total(rows) = begin s = 0.0; for r in rows; s += sum(r); end; s end
@traceable r8a_addto!(rows, i, a) = begin rows[i][1] += a; rows end
@traceable r8a_newton(f, d, z) = begin for _ in 1:4; z -= f(z) / d(z); end; z end
bodies = (
    center = :(begin v = copy(x); r8a_center!(v); sum(abs.(v)) + v[2] end),
    cumul = :(begin c = r8a_cumul(x); c[end] + 2c[2] end),
    outer = :(begin A = zeros(4, 3); r8a_outer!(A, x); sum(A) + A[2, 3] end),
    pos = :(begin p = r8a_pos(x); length(p) + sum(p .^ 2) end),
    default = :(begin a = r8a_default(x, Float64[]); w = copy(x); b = r8a_default(x, w); sum(a) + 10w[1] + 100b[1] end),
    clip = :(begin v = 3 .* x; r8a_clip(v, 2.0) + 10sum(v) end),
    relu = :(sum(r8a_relu(x)) + 10x[3]),
    smooth = :(begin v = copy(x); w = r8a_smooth(v, 3); w[2] + 10v[2] end),
    split = :(begin lo, hi = r8a_split(x); sum(lo) + 10length(hi) + 100hi[end] end),
    stats = :(begin s = r8a_stats(x); s.mean + 2s.low + 3s.sorted[2] end),
    scale = :(begin v = copy(x); r8a_scale!(v; b = 3.0); r8a_scale!(v, 0.5); v[1] + 10v[4] end),
    bubble = :(begin v = copy(x); r8a_bubble!(v); sum(v .* (1:4)) end),
    applied = :(begin k = 3.0; v = r8a_apply(q -> k * q + x[1], x); sum(v .* (1:4)) end),
    gauss = :(begin A = [4.0 1.0 0.5; 1.0 3.0 x[1]; 0.5 x[2] 5.0]; z = r8a_gauss(A, x[1:3]); z[1] + 10z[2] + 100z[3] end),
    push2 = :(begin v = copy(x); n = r8a_push2!(v, 3.0); n + sum(v) + v[end] end),
    groups = :(begin g = [Float64[] for _ in 1:2]; for q in x; push!(g[q > 1 ? 1 : 2], q); end; sum(g[1]) + 10length(g[2]) end),
    groups2 = :(begin g = [Float64[], Float64[]]; for (i, q) in enumerate(x); k = isodd(i) ? 1 : 2; push!(g[k], q * i); end; r8a_total(g) + g[2][1] end),
    addto = :(begin rows = [copy(x), 2 .* x]; r8a_addto!(rows, 2, 1.0); r8a_total(rows) + rows[2][1] end),
    newton = :(r8a_newton(z -> z^2 - x[4], z -> 2z, 1.0)),
    addloop = :(begin rows = [copy(x), 2 .* x, 3 .* x]; for i in 1:3; rows[i][2] += i; rows[i] .*= 2; end; sum(sum, rows) end),
    pushrows = :(begin rows = Vector{Float64}[]; for i in 1:3; push!(rows, i .* x); end; rows[2][1] = 7.0; r8a_total(rows) + rows[2][1] + length(rows) end),
    pushloop2 = :(begin rows = Vector{Float64}[]; for i in 1:3; r = zeros(i); for j in 1:i; r[j] = x[j]; end; push!(rows, r); end; r8a_total(rows) + length(rows[3]) end),
    swaprows = :(begin rows = [copy(x), 2 .* x]; rows[1], rows[2] = rows[2], rows[1]; rows[1][1] + 10rows[2][1] end),
    swapcols = :(begin A = [x[i] * j for i in 1:4, j in 1:3]; for i in 1:4; A[i, 1], A[i, 3] = A[i, 3], A[i, 1]; end; sum(A[:, 1]) + 10sum(A[:, 3]) end),
    normcols = :(begin A = [x[i] + j for i in 1:4, j in 1:3]; for c in eachcol(A); c ./= sum(c); end; sum(A) + A[2, 2] end),
    normrows = :(begin A = [x[i] + j for i in 1:4, j in 1:3]; for i in axes(A, 1); r = @view A[i, :]; r .-= minimum(r); end; sum(A) + A[2, 2] end),
    sorting = :(begin p = sortperm(x); v = x[p]; w = sort(x; rev = true); v[1] + 10w[1] + p[1] end),
    dict = :(begin d = Dict{Int,Float64}(); for (i, q) in enumerate(x); k = i % 2; d[k] = get(d, k, 0.0) + q; end; d[0] + 10d[1] end),
    dictrows = :(begin d = Dict(:a => copy(x), :b => 2 .* x); d[:a][1] += 3.0; d[:b][2] = d[:a][1]; d[:a][1] + d[:b][2] + sum(d[:b]) end),
    fib = :(begin a, b = x[1], x[2]; for _ in 1:5; a, b = b, a + b; end; a end),
    closuresum = :(begin total = 0.0; add(q) = begin total += q; total end; for q in x; add(q); end; total end),
    memo = :(begin memo = zeros(6); fib!(m, n) = begin n <= 2 && return 1.0; m[n] > 0 && return m[n]; m[n] = fib!(m, n - 1) + fib!(m, n - 2); m[n] end; fib!(memo, 6) + memo[5] + x[1] end),
    letloop = :(begin s = 0.0; for i in 1:4; let q = x[i], w = q^2; s += q * w; end; end; s end),
    letshadow = :(begin v = copy(x); s = let v = v[2:3]; v[1] = 9.0; sum(v); end; s + v[2] end),
    dolist = :(begin w = map(enumerate(x)) do (i, q); q > 0 ? q * i : 0.0; end; sum(w) + w[4] end),
    dofilter = :(begin w = filter(q -> q > 0, x); push!(w, 1.0); sum(w) * length(w) end),
    reduce_ = :(begin m = foldl((a, b) -> a > b ? a : b, x; init = -Inf); m + reduce(+, x) + mapreduce(abs, max, x) end),
    ints = :(begin c = zeros(Int, 3); for q in x; k = q < 0 ? 1 : q < 1 ? 2 : 3; c[k] += 1; end; c[1] + 10c[2] + 100c[3] + x[1] end),
    intdiv = :(begin c = [3, 7, 9]; c .= c .÷ 2; c[1] += 5; sum(c) + mod(c[3], 3) + x[1] end),
    tuplestate = :(begin st = (x[1], copy(x)); for i in 1:3; a, v = st; v = v .+ a; st = (a + 1, v); end; st[1] + sum(st[2]) end),
    records = :(begin ps = [(; m = 1.0, p = x[1]), (; m = 2.0, p = x[2])]; e = 0.0; for p in ps; e += p.m * p.p^2; end; e end),
    record_up = :(begin r = (; a = x[1], b = copy(x)); r = merge(r, (; a = 5.0)); r.b[2] = 7.0; r.a + sum(r.b) end),
    whiles = :(begin a, n = 100.0, 0; while a > 1; a /= 2 + x[1]; n += 1; end; a + n end),
    conv = :(begin k = [0.25, 0.5, 0.25]; out = zeros(length(x) + 2); for i in eachindex(x), j in eachindex(k); out[i+j-1] += x[i] * k[j]; end; sum(out .* (1:6)) end),
    running = :(begin best, at = -Inf, 0; for (i, q) in enumerate(x); if q > best; best, at = q, i; end; end; best + at end),
    recursion = :(begin gc(a, b) = b == 0 ? a : gc(b, a % b); gc(48, 36) + x[1] end),
    stack = :(begin st = [1]; seen = Int[]; while !isempty(st); n = pop!(st); push!(seen, n); n < 4 && (push!(st, 2n); push!(st, 2n + 1)); end; sum(seen .* (1:length(seen))) + x[1] end),
    logpi = :(begin c = log(2pi); n = length(x); s = 0.0; for q in x; s -= (c + q^2) / 2; end; s + n end),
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

runall(bodies, (:H, :P, :D), :r8a)
end

error("compare the verdicts with main")
