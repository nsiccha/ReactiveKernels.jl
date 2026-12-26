module R10u10
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u10_uplus(a) = begin a = +a; a[1] = 9.0; a[2] end
@traceable u10_last!(a) = begin a[end] = 0.0; nothing end
@traceable u10_row!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable u10_add!(rows) = begin push!(rows, [5.0]); nothing end
@traceable u10_nine!(q) = begin q[1] = 9.0; q[2] end
@traceable u10_first(f, q) = f(q)
@traceable u10_each(f, rows) = f.(rows)
@traceable u10_eachc(f, rows) = [f(r) for r in rows]
@traceable u10_same(a) = a
v = [1.0, 3.0]; println("+a: ", u10_uplus(v), " ", v, " ", (+v) === v, " ", which(+, (Vector{Float64},)))
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
bodies = (
    # shorter forms of the findings
    grown = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; u10_row!(rows); length(rows) < 3 && u10_add!(rows); end), :(s)),
    grown5 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; rows[2][1] = 7.0; length(rows) < 3 && push!(rows, [5.0]); end), :(s)),
    grown6 = prog(:(s = 0.0), :(for i in eachindex(rows); s = 2s + rows[i][1]; u10_row!(rows); length(rows) < 3 && u10_add!(rows); end), :(s)),
    fcall = prog(:(u10_first.(u10_nine!, rows)), :(rows[1][1])), pipe = prog(:(rows .|> u10_nine!), :(rows[1][1])), pipe2 = prog(:(y = rows .|> u10_nine! .|> abs), :(y[1] + rows[1][1])),
    lam = prog(:(u10_each(q -> (q[1] = 9.0; q[2]), rows)), :(rows[1][1])), lamc = prog(:(u10_eachc(q -> (q[1] = 9.0; q[2]), rows)), :(rows[1][1])), lamn = prog(:(u10_each(u10_nine!, rows)), :(rows[1][1])), lamcap = prog(:(c = 9.0), :(u10_each(q -> (q[1] = c; q[2]), rows)), :(rows[1][1])), lamloc = prog(:(g(q) = (q[1] = 9.0; q[2])), :(u10_each(g, rows)), :(rows[1][1])),
    rec = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; (r -> u10_nine!(r.m)).(rs); rs[1].m[1] end), recc = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; [u10_nine!(r.m) for r in rs]; rs[1].m[1] end), recl = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; for r in rs; u10_nine!(r.m); end; rs[1].m[1] end),
    recf = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; f(r) = u10_nine!(r.m); f.(rs); rs[1].m[1] end),
    pushc = prog(:(rows .|> (q -> push!(q, 1.0))), :(length(rows[1]))), foldl1 = prog(:(y = u10_first.(Ref(q -> (q[1] = 9.0; q[2])), rows)), :(y[1] + rows[1][1])),
    tern = prog(:(f = x[1] > 0 ? u10_nine! : sum), :(f.(rows)), :(rows[1][1])), recfun = prog(:(r = (f = u10_nine!, c = 1.0)), :(r.f.(rows)), :(rows[1][1])), nested = prog(:(g = [rows]), :(u10_each.(u10_nine!, g)), :(rows[1][1])), nested2 = prog(:(g = [rows]), :((h -> u10_nine!.(h)).(g)), :(rows[1][1])),
    # a loop's array that is taken up again
    win = :(begin w = zeros(2); s = 0.0; for i in 1:3; w[1] += 1.0; s = 2s + w[1]; w = x[i:i+1]; end; s + sum(x) end), winA = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; c = zeros(4); for j in 1:2; c .+= 1.0; c = A[:, j]; end; sum(A) + c[1] end),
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

runall(bodies, (:P,), :r10u10)
end

error("compare the verdicts with main")
