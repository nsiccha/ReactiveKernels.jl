module R10v6
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable v6_bump!(v, i) = begin v[i] += 1.0; nothing end
@traceable v6_row!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable v6_add!(rows) = begin push!(rows, [5.0]); nothing end
@traceable v6_reb(a) = begin w = zeros(4); z = zeros(4); a = 2 .* a; for i in 1:3; z = w; w = a; a[i] += 1.0; end; sum(z) + 10sum(w) end
@traceable v6_total(f, rows) = begin y = f.(rows); sum(y) end
v(parts...) = Expr(:block, :(w = zeros(4)), :(z = zeros(4)), :(v = 2 .* x), parts...)
rr(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), :(s = 0.0), parts...)
bodies = (
    min1 = v(:(for i in 1:2; z = w; w = v; v[1] += 1.0; end), :(z[1])), min2 = :(begin l = Vector{Float64}[]; w = zeros(4); v = 2 .* x; for i in 1:2; w = v; v[1] += 1.0; push!(l, v); end; l[1][1] + w[1] end),
    thru = v(:(for i in 1:3; z = v; z[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), thrub = v(:(for i in 1:3; z = v; v6_bump!(z, i); if i == 1; w = v; end; end), :(sum(w) + z[1])),
    best = v(:(s = -10.0), :(for i in 1:3; z = v; v[i] -= 1.0; if sum(v) > s; w = v; s = sum(v); end; end), :(sum(w) + z[1] + s)), bestc = v(:(s = -10.0), :(for i in 1:3; z = copy(v); v[i] -= 1.0; if sum(v) > s; w = copy(v); s = sum(v); end; end), :(sum(w) + z[1] + s)),
    dots = :(begin B = zeros(4, 2); C = zeros(4, 2); A = 2 .* [x[i] * j for i in 1:4, j in 1:2]; for j in 1:2; C = A; A[:, j] .= 0.5; if j == 1; B = A; end; end; sum(B) + C[1, 1] end),
    reb = :(begin v = 2 .* x; y = v6_reb(v); y + v[1] end), seco = :(begin w = zeros(4); z = zeros(4); v = 2 .* x; for i in 1:2; v = v .+ 1; end; for i in 1:3; z = w; w = v; v[i] += 1.0; end; sum(z) + 10sum(w) end),
    lastw = v(:(for i in 1:3; w = v; v[i] += 1.0; end), :(sum(w) + sum(v))), wcond = v(:(while w[1] < 5; w = v; v[1] += 1.0; end), :(sum(w) + sum(v))), inp = :(begin w = zeros(4); z = zeros(4); for i in 1:3; z = w; w = x; x[i] += 1.0; end; sum(z) + x[1] end),
    letb = v(:(for i in 1:3; z = w; let q = 1.0; w = v; v[i] += q; end; end), :(sum(z) + 10sum(w))), compr = :(begin w = zeros(4); z = zeros(4); v = 2 .* x; y = [begin z = w; w = v; v[i] += 1.0; z[1] end for i in 1:3]; sum(y) + v[1] end),
    two = v(:(for i in 1:2; z = w; w = v; for j in 1:2; v[j] += 1.0; end; end), :(z[1] + 10w[2])), ints = :(begin z = zeros(Int, 3); w = zeros(Int, 3); v = 2 .* [1, 2, 3]; for i in 1:3; z = w; w = v; v[i] += 1; end; sum(z) + 10sum(w) + x[1] end),
    once = rr(:(y = v6_total(q -> (q[1] = 9.0; q[2]), rows)), :(y)), fresh = rr(:(y = v6_total(q -> (q[1] = 9.0; q[2]), [copy(r) for r in rows])), :(y + rows[1][1])),
    g1 = rr(:(for r in rows; s = 2s + r[1]; v6_row!(rows); length(rows) < 4 && v6_add!(rows); end), :(s + 10rows[2][1])), g2 = rr(:(for (i, r) in enumerate(rows); s = 2s + r[1]; i < 3 && v6_add!(rows); rows[1][1] = 7.0; end), :(s + 10rows[1][1])), g3 = rr(:(for k in 1:2; for r in rows; s = 2s + r[1]; length(rows) < 5 && push!(rows, [1.0]); v6_row!(rows); end; end), :(s + length(rows))),
    g4 = rr(:(for r in rows; for q in r; s = 0.5s + q; end; length(rows) < 4 && push!(rows, copy(r)); v6_row!(rows); end), :(s + length(rows))), g5 = rr(:(for r in rows; s += r[1]; rows = [q .+ 1 for q in rows]; v6_row!(rows); push!(rows, [2.0]); end), :(s + length(rows) + rows[2][1])), g6 = rr(:(for r in rows; r[1] = 3.0; s += sum(r); length(rows) < 4 && push!(rows, [2.0]); end), :(s + rows[1][1])),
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

runall(bodies, (:H, :P), :r10v6)
end

error("compare the verdicts with main")
