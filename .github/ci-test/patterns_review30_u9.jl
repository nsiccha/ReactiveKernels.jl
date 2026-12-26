module R10u9
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u9_last!(a) = begin a[end] = 0.0; nothing end
@traceable u9_row!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable u9_add!(rows) = begin push!(rows, [5.0]); nothing end
@traceable u9_nine!(q) = begin q[1] = 9.0; nothing end
@traceable u9_first(f, q) = f(q)
@traceable u9_with(f, q, c) = f(q) * c
@traceable u9_same(a) = a
@traceable u9_pipe(a) = begin a = a |> u9_same; a[1] = 9.0; a[2] end
@traceable u9_uplus(a) = begin a = +a; a[1] = 9.0; a[2] end
@traceable u9_push(rows) = begin o = rows[2]; rows = 2 .* rows; push!(rows, o); rows[3][1] = 9.0; rows[1][1] end
@traceable u9_push2(rows) = begin o = rows[2]; b = 2 .* rows; push!(b, o); b[3][1] = 9.0; b[1][1] end
@traceable u9_push3(rows) = begin b = [q .+ 1 for q in rows]; push!(b, rows[2]); b[3][1] = 9.0; b[1][1] end
@traceable u9_wrap(a) = begin a = [a, 2 .* a]; a[1][1] = 9.0; a[2][1] end
@traceable u9_wrapb(a) = begin b = [a, 2 .* a]; b[1][1] = 9.0; b[2][1] end
@traceable u9_shal(rows) = begin rows = rows[1:2]; rows[1][1] = 9.0; rows[2][1] end
@traceable u9_shalb(rows) = begin b = copy(rows); b[1][1] = 9.0; b[2][1] end
@traceable u9_shalf(rows) = begin rows = [r for r in rows if r[1] > 0]; rows[1][1] = 9.0; rows[2][1] end
@traceable u9_kwcall(; f, q) = f(q)
struct U9S; m::Vector{Float64}; n::Float64; end
Base.:-(r::U9S) = U9S(r.m, -r.n)
@traceable u9_neg(r) = begin r = -r; u9_nine!(r.m); r.m[2] + r.n end
@traceable u9_negb(r) = begin b = -r; u9_nine!(b.m); b.m[2] + b.n end
@traceable u9_strm(r) = begin u9_nine!(r.m); r.m[2] + r.n end
@traceable u9_callr(r, a) = r.f(a)
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
bodies = (
    # a loop over a list that is written and grown
    grown = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; u9_row!(rows); length(rows) < 3 && u9_add!(rows); end), :(s)),
    grown2 = prog(:(s = 0.0), :(for (i, r) in enumerate(rows); s = 2s + r[1]; rows[2][1] = 7.0; i == 1 && u9_add!(rows); end), :(s)),
    grown3 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; r[1] > 100 && u9_add!(rows); u9_row!(rows); end), :(s)),
    grown4 = prog(:(s = 0.0), :(for i in 1:2; s = 2s + rows[i][1]; u9_row!(rows); u9_add!(rows); end), :(s + length(rows))),
    # a function among the arguments of a dotted call
    fcall = prog(:(u9_first.(u9_nine!, rows)), :(rows[1][1])), fcallc = prog(:(y = u9_with.(q -> (q[1] = 9.0; q[2]), rows, [1.0, 2.0])), :(y[2] + rows[1][1])), fcallg = prog(:([u9_first(u9_nine!, q) for q in rows]), :(rows[1][1])), fcallm = prog(:(map(q -> u9_first(u9_nine!, q), rows)), :(rows[1][1])),
    fsum = :(begin g = [[2 .* x], [3 .* x]]; f = q -> begin q[1] = 9.0; q[2] end; y = sum.(f, g); y[1] + g[1][1][1] end), fsum2 = :(begin g = [2 .* x, 3 .* x]; c = zeros(2); y = sum.(q -> (c[1] += q; q), g); y[1] + c[1] end),
    # the array of an earlier pass
    pass = :(begin v = copy(x); for i in 1:2; u9_last!(v); v = x[1:4]; end; x[4] end), pass2 = :(begin v = zeros(4); for i in 1:2; v[4] = 0.0; v = x[1:4]; end; x[4] end), pass3 = :(begin v = 2 .* x; for q in v; u9_last!(v); v = x[1:4]; end; x[4] end), pass4 = :(begin v = copy(x); k = 0; while k < 2; k += 1; v[4] = 0.0; v = x[1:4]; end; x[4] end),
    pass5 = :(begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 0.0; v = w[1:4]; end; w[4] end), pass6 = :(begin v = zeros(4); s = 0.0; for i in 1:2; v[4] += 1.0; s = 2s + v[4]; v = x[1:4]; end; s + x[4] end), pass7 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; v = zeros(4); for j in 1:2; v[1] = 9.0; v = A[:, j]; end; A[1, 1] end),
    pipe = :(begin v = 2 .* x; y = u9_pipe(v); y + v[1] end), uplus = :(begin v = 2 .* x; y = u9_uplus(v); y + v[1] end), uplus2 = :(begin v = 2 .* x; w = +v; w[1] = 9.0; v[1] end),
    pusho = prog(:(y = u9_push(rows)), :(y + rows[2][1])), pusho2 = prog(:(y = u9_push2(rows)), :(y + rows[2][1])), pusho3 = prog(:(y = u9_push3(rows)), :(y + rows[2][1])), pusho4 = prog(:(b = [q .+ 1 for q in rows]), :(push!(b, rows[2])), :(b[3][1] = 9.0), :(rows[2][1])),
    wrap = :(begin v = 2 .* x; y = u9_wrap(v); y + v[1] end), wrapb = :(begin v = 2 .* x; y = u9_wrapb(v); y + v[1] end), shal = prog(:(y = u9_shal(rows)), :(y + rows[1][1])), shalb = prog(:(y = u9_shalb(rows)), :(y + rows[1][1])), shalf = prog(:(y = u9_shalf(rows)), :(y + rows[1][1])),
    neg = :(begin r = U9S(2 .* x, 1.0); y = u9_neg(r); y + r.m[1] end), negb = :(begin r = U9S(2 .* x, 1.0); y = u9_negb(r); y + r.m[1] end), strm = :(begin r = U9S(2 .* x, 1.0); y = u9_strm(r); y + r.m[1] end),
    callr = :(begin v = 2 .* x; y = u9_callr((f = u9_same, c = 1.0), v); y[2] end), callr2 = :(begin v = 2 .* x; r = (f = u9_same, c = 1.0); r.f(v)[2] end),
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

runall(bodies, (:H, :P, :D), :r10u9)
end

error("compare the verdicts with main")
