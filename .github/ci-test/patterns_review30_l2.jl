module R9l2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable l2_bump!(a, i) = begin a[i] += 1.0; nothing end
@traceable l2_zero!(a) = begin a[end] = 0.0; nothing end
@traceable l2_same(a) = a
@traceable l2_pick(a, c) = begin if c > 5; a = 2 .* a; end; a end
@traceable l2_scale!(a, c) = begin for i in eachindex(a); a[i] *= c; end; a end
@traceable l2_count(v, q) = begin n = 0; for t in v; if t > q; n += 1; end; end; n > 0 end
@traceable l2_five(v) = begin a, b, c, d, e = 1v, 2v, 3v, 4v, 5v; f = 6v; s = 0.0
  for p in a; for q in b; for r in c; for t in d; for u in e; for w in f; s = 0.5s + p + q * r + t * u + w; l2_zero!(f); w < 1 && break; end; l2_zero!(e); end; l2_zero!(d); end; l2_zero!(c); end; l2_zero!(b); end; l2_zero!(a); end; s end
@traceable l2_let!(v) = begin let v = v; v[1] = 9.0; end; v[1] + v[2] end
@traceable l2_letloop!(v) = begin s = 0.0; for q in v; let w = v; s = 2s + q; w[4] = 1.0; end; end; s end
@traceable l2_smooth(v, n) = begin u = copy(v); for k in 1:n; w = copy(u); for i in 2:length(u)-1; w[i] = (u[i-1] + u[i] + u[i+1]) / 3; end; u = w; end; u end
@traceable l2_newton(v) = begin y = 1.0 .* v; for i in 1:length(y); step = y ./ 10; if maximum(abs.(step)) > 0.1; y = y .- step; end; l2_scale!(y, 0.9); end; sum(y) end
bodies = (
    tern_same = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); v = i > 9 ? 0.5 .* v : v; s = 2s + q; l2_zero!(v); end; s end),
    ifelse_same = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); v = ifelse(i > 9, 0.5 .* v, v); s = 2s + q; l2_zero!(v); end; s end),
    ifval_same = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); v = if i > 9; 0.5 .* v; else; v; end; s = 2s + q; l2_zero!(v); end; s end),
    pick_same = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); v = l2_pick(v, i); s = 2s + q; l2_zero!(v); end; s end),
    id_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = l2_same(v); s = 2s + q; l2_zero!(v); end; s end),
    vec_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = vec(v); s = 2s + q; l2_zero!(v); end; s end),
    resh_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = reshape(v, 4); s = 2s + q; l2_zero!(v); end; s end),
    float_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = float(v); s = 2s + q; l2_zero!(v); end; s end),
    conv_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = convert(Vector{Float64}, v); s = 2s + q; l2_zero!(v); end; s end),
    let_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = let u = v; u; end; s = 2s + q; l2_zero!(v); end; s end),
    ret_same = :(begin v = 2 .* x; s = 0.0; for q in v; v = l2_scale!(v, 0.5); s = 2s + q; end; s end),
    ret_same2 = :(begin v = 2 .* x; s = 0.0; for q in v; w = v; w = l2_scale!(w, 0.5); s = 2s + q; end; s + v[1] end),
    late_new = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; l2_zero!(v); v = 3 .* v; end; s + v[1] end),
    late_new_if = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; l2_zero!(v); if s > 1; v = 3 .* v; end; end; s + v[1] end),
    # stored directly, the header a zip made before
    zip_direct = :(begin v = 2 .* x; w = 3 .* x; z = zip(w, v); s = 0.0; for (p, q) in z; s = 2s + p * q; v[4] = 0.0; end; s end),
    zip_noloop = :(begin v = 2 .* x; w = 3 .* x; z = zip(w, v); l2_zero!(v); s = 0.0; for (p, q) in z; s = 2s + p * q; end; s end),
    zip_noloop2 = :(begin v = 2 .* x; w = 3 .* x; z = zip(w, v); v[1] = 9.0; s = 0.0; for (p, q) in z; s = 2s + p * q; end; s end),
    zip_sum = :(begin v = 2 .* x; w = 3 .* x; z = zip(w, v); v[1] = 9.0; sum(p * q for (p, q) in z) end),
    row_views = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for r in eachrow(A); s = 2s + r[2]; l2_scale!(A, 0.5); end; s end),
    col_views = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for r in eachcol(A); r[1] = 5.0; s = 2s + sum(r); end; s + sum(A) end),
    vec_call = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for q in vec(A); s = 0.5s + q; l2_scale!(A, 0.5); end; s end),
    vec_enum = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for (i, q) in enumerate(vec(A)); s = 0.5s + i * q; A[4, 2] = 7.0; end; s end),
    vec_t = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for q in vec(A'); s = 0.5s + q; end; for q in vec(permutedims(A)); s = 0.5s + q; end; s end),
    vec_view = :(begin A = [x[i] * j for i in 1:4, j in 1:3]; s = 0.0; for q in vec(view(A, 2:3, 1:2)); s = 0.5s + q; A[3, 2] = 8.0; end; s end),
    vec_vec = :(begin v = 2 .* x; s = 0.0; for q in vec(v); s = 0.5s + q; v[4] = 7.0; end; s end),
    vec_range = :(begin s = x[1]; for q in vec(1:3); s = 0.5s + q; end; for q in vec([1 2; 3 4]); s = 0.5s + q; end; s end),
    vec_gen = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; b = [2q for q in vec(A)]; c = sum(q * i for (i, q) in enumerate(vec(A))); b[2] + 10b[5] + c end),
    vec_zip = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for (p, q) in zip(vec(A), 1:8); s = 0.5s + p * q; end; for q in reverse(vec(A)); s = 0.5s + q; end; s end),
    comp_write = :(begin v = 2 .* x; b = [begin l2_zero!(v); q; end for q in v]; sum(b) end),
    comp_write2 = :(begin v = copy(x); b = [begin l2_zero!(v); q; end for q in v]; sum(b) end),
    comp_loop = :(begin v = 2 .* x; b = [begin s = 0.0; for q in v; s = 0.5s + q * i; end; s; end for i in 1:3]; sum(b) end),
    comp_loop2 = :(begin b = [begin u = i .* x; s = 0.0; for q in u; s = 0.5s + q * i; l2_zero!(u); end; s; end for i in 1:3]; sum(b) end),
    foreach_w = :(begin v = 2 .* x; s = zeros(1); foreach(v) do q; s[1] += q; l2_zero!(v); end; s[1] end),
    letp = :(begin v = copy(x); l2_let!(v) + v[1] end),
    letp2 = :(l2_let!(2 .* x) + l2_letloop!(3 .* x)),
    depth6 = :(l2_five(x[1:2])),
    smooth = :(sum(l2_smooth(x, 3)) + l2_smooth(2 .* x, 2)[2]),
    newton = :(l2_newton(x)),
    grid = :(begin best = Inf; arg = 0.0; for a in 0.0:0.5:2.0, b in x; l = (a - b)^2 + a; if l < best; best = l; arg = a; end; end; best + 10arg end),
    # helper given the array a loop only measures
    len_only = :(begin v = 2 .* x; n = 0; for i in 1:length(v); w = v .- v[i]; if sum(w) > 0; v = w; end; l2_scale!(v, 0.5); n += 1; end; sum(v) + n end),
    mat_only = :(begin A = [x[i] * j for i in 1:4, j in 1:4]; for k in 1:size(A, 1); if A[k, k] < 1; A = A .+ 1; end; l2_scale!(A, 0.5); end; sum(A) end),
    rows_only = :(begin v = 2 .* x; for i in eachindex(v), j in 1:2; if i == j; v = v .+ 1; end; l2_bump!(v, j); end; sum(v) end),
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

runall(bodies, (:H,), :r9l2)
end

error("compare the verdicts with main")
