module R9f1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable f1_zero!(a) = begin a[end] = 0.0; nothing end
@traceable f1_scale!(a, c) = begin for i in 1:length(a); a[i] = a[i] * c; end; a end
@traceable f1_twice(v, w) = begin s = 0.0; for q in v; s = 2s + q; f1_zero!(w); s += v[4]; end; s + w[1] end
@traceable f1_half(q) = begin s = 0.0; for a in q; s += a / 2; end; s end
@traceable f1_center(q) = q .- sum(q) / length(q)
bodies = (
    deep = :(begin s = 0.0; a1 = 1 .* x[1:2]; a2 = 2 .* x[1:2]; a3 = 3 .* x[1:2]; a4 = 4 .* x[1:2]; a5 = 5 .* x[1:2]; a6 = 6 .* x[1:2]; a7 = 7 .* x[1:2]; a8 = 8 .* x[1:2]; a9 = 9 .* x[1:2]; for q1 in a1; s = 0.5s + q1; for q2 in a2; s = 0.5s + q2; for q3 in a3; s = 0.5s + q3; for q4 in a4; s = 0.5s + q4; for q5 in a5; s = 0.5s + q5; for q6 in a6; s = 0.5s + q6; for q7 in a7; s = 0.5s + q7; for q8 in a8; s = 0.5s + q8; for q9 in a9; s = 0.5s + q9; f1_zero!(a9); end; f1_zero!(a8); end; f1_zero!(a7); end; f1_zero!(a6); end; f1_zero!(a5); end; f1_zero!(a4); end; f1_zero!(a3); end; f1_zero!(a2); end; f1_zero!(a1); end;  s end),
    deep0 = :(begin s = 0.0; a1 = 1 .* x[1:2]; a2 = 2 .* x[1:2]; a3 = 3 .* x[1:2]; a4 = 4 .* x[1:2]; a5 = 5 .* x[1:2]; a6 = 6 .* x[1:2]; a7 = 7 .* x[1:2]; a8 = 8 .* x[1:2]; a9 = 9 .* x[1:2]; for q1 in a1; s = 0.5s + q1; for q2 in a2; s = 0.5s + q2; for q3 in a3; s = 0.5s + q3; for q4 in a4; s = 0.5s + q4; for q5 in a5; s = 0.5s + q5; for q6 in a6; s = 0.5s + q6; for q7 in a7; s = 0.5s + q7; for q8 in a8; s = 0.5s + q8; for q9 in a9; s = 0.5s + q9; end; end; end; end; end; end; end; end; end;  s end),
    newif = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; if s > 1; v = 3 .* v; f1_zero!(v); end; end; s + v[1] end),
    newifn = :(begin v = 2 .* x; u = v; s = 0.0; for i in 1:4; s = 2s + u[i]; if s > 1; v = 3 .* v; f1_zero!(v); end; end; s + v[1] end),
    toother = :(begin v = 2 .* x; w = copy(x); s = 0.0; for q in v; if q > 1; v = w; end; f1_zero!(v); s = 2s + q; end; s + v[1] + w[4] end),
    twice = :(begin v = 2 .* x; f1_twice(v, v) + 100v[4] end),
    twice2 = :(begin v = 2 .* x; w = 3 .* x; f1_twice(v, w) + 100v[4] + w[4] end),
    same2 = :(begin v = 2 .* x; s = 0.0; for p in v; for q in v; s = 0.5s + p * q; f1_zero!(v); end; end; s end),
    zip2 = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for (p, q) in zip(v, w); s = 0.5s + p * q; f1_zero!(v); f1_zero!(w); end; s end),
    clos = :(begin v = 2 .* x; s = 0.0; for q in v; g(t) = t + q; f1_zero!(v); h = [g(k) for k in 1:2]; s = 0.5s + sum(h); end; s end),
    comp = :(begin v = 2 .* x; s = 0.0; for q in v; h = [begin t = k * q; for j in 1:2; t += j; end; t; end for k in 1:2]; f1_zero!(v); s = 0.5s + sum(h); end; s end),
    grown = :(begin v = 2 .* x; out = Float64[]; for (i, q) in enumerate(v); push!(out, q); u = copy(out); push!(u, 1.0); f1_zero!(v); i == 1 && append!(out, [1.0, 2.0]); end; sum(out) + length(out) end),
    sortin = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; sort!(v); end; s + v[1] end),
    rever = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(reverse(v)); s = 2s + q; f1_scale!(v, 0.5); end; s + v[1] end),
    brk = :(begin v = 2 .* x; s = 0.0; for q in v; if q > 2; f1_scale!(v, 0.5); break; end; s = 2s + q; f1_scale!(v, 2.0); end; s + v[1] end),
    recs = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; s = 0.0; for r in rs; for q in r.m; s = 0.5s + q * r.s; end; rs[2] = (m = x .+ 1, s = 3.0); end; s end),
    colsum = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; y = sum.(eachcol(A)); y[1] + 10y[2] end),
    colf = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; y = f1_half.(eachcol(A)); y[1] + 10y[2] end),
    rowsum = :(begin rows = [2 .* x, 3 .* x]; y = sum.(rows); y[1] + 10y[2] end),
    rowf = :(begin rows = [2 .* x, 3 .* x]; y = f1_half.(rows); y[1] + 10y[2] end),
    rowc = :(begin rows = [2 .* x, 3 .* x]; y = f1_center.(rows); y[1][1] + 10y[2][2] end),
    rowlam = :(begin rows = [2 .* x, 3 .* x]; y = (r -> r[1] + r[2]).(rows); y[1] + 10y[2] end),
    rowlen = :(begin rows = [2 .* x, 3 .* x]; y = length.(rows); y[1] + 10y[2] + x[1] end),
    maxc = :(begin rows = [2 .* x, 3 .* x]; y = maximum.(rows); y[1] + 10y[2] end),
    stepr = :(begin s = 0.0; for a in 0.0:0.5:2.0; s = 2s + a; end; s + x[1] end),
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

runall(bodies, (:H, :D), :r9f1)
end

error("compare the verdicts with main")
