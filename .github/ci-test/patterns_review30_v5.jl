module R10v5
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
function show_module(n, body)
    f = Symbol(:sh_, n); M = @__MODULE__
    Core.eval(M, :(@traceable $f(x) = $body)); k = Core.eval(M, :(@kernel $(Symbol(:k, f))(s::Float64, x::Vector{Float64}) = begin q = $f(x); total = s * q end))
    src = try string(jax_source(k; have = (:s, :x), want = :total, data = (:x,))) catch e; first(sprint(showerror, e), 300) end
    println("#### ", n); ls = split(src, "\n"); a = something(findfirst(l -> occursin(r"^def _.*_np(_\d+)?\(", l) && !startswith(l, "def _rk_"), ls), 1); b = something(findfirst(l -> startswith(l, "class Prep"), ls), min(length(ls), a + 30)) - 1
    foreach(l -> isempty(strip(l)) || println("  ", first(l, 150)), ls[a:min(b, a + 45)])
end
# the same with the arrays that share it made before `v`
@traceable v5_same(a) = a
@traceable v5_bump!(v, i) = begin v[i] += 1.0; nothing end
@traceable v5_in(x) = begin w = zeros(4); z = zeros(4); u = 2 .* x; for i in 1:3; z = u; u[i] += 1.0; if i == 1; w = u; end; end; sum(w) + z[1] end
v(parts...) = Expr(:block, :(w = zeros(4)), :(z = zeros(4)), :(v = 2 .* x), parts...)
A(parts...) = Expr(:block, :(B = zeros(4, 2)), :(C = zeros(4, 2)), :(c = zeros(4)), :(d = zeros(4)), :(A = 2 .* [x[i] * j for i in 1:4, j in 1:2]), parts...)
bodies = (
    shift = v(:(for i in 1:3; z = w; w = v; v[i] += 1.0; end), :(sum(z) + 10sum(w))), shiftb = v(:(for i in 1:3; z = w; w = v; v5_bump!(v, i); end), :(sum(z) + 10sum(w))),
    keptif = v(:(for i in 1:3; z = v; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), keptb = v(:(for i in 1:3; z = v; v5_bump!(v, i); if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptdot = v(:(for i in 1:3; z = v; v .+= i; if i == 1; w = v; end; end), :(sum(w) + z[1])), keptview = v(:(for i in 1:3; z = view(v, 1:2); v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptsame = v(:(for i in 1:3; z = v5_same(v); v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), keptnoz = v(:(for i in 1:3; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptold = v(:(for i in 1:3; if i == 1; w = v; end; v[i] += 1.0; end), :(sum(w) + z[1])), keptz2 = v(:(for i in 1:3; if i == 1; w = v; end; z = v; v[i] += 1.0; end), :(sum(w) + z[1])),
    cont = v(:(for i in 1:3; if i == 1; w = v; continue; end; z = v; v[i] += 1.0; end), :(sum(w) + z[1])), brk = v(:(for i in 1:3; z = v; v[i] += 1.0; i == 2 && break; w = v; end), :(sum(w) + 10sum(z))),
    brk2 = v(:(for i in 1:3; w = v; i == 2 && break; v[i] += 1.0; end), :(sum(w) + 10sum(v))),
    whil = v(:(i = 0), :(while i < 3; i += 1; z = v; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    nest = v(:(for i in 1:2; z = v; for j in 1:2; v[j] += 1.0; end; if i == 1; w = v; end; end), :(sum(w) + z[1])), nest2 = v(:(for i in 1:2; for j in 1:2; z = v; v[j] += 1.0; end; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    nest3 = v(:(for i in 1:2; for j in 1:2; z = v; v[j] += 1.0; if j == 1; w = v; end; end; end), :(sum(w) + z[1])),
    listz = :(begin l = Vector{Float64}[]; z = zeros(4); v = 2 .* x; for i in 1:3; z = v; v[i] += 1.0; push!(l, v); end; sum(l[1]) + z[1] end), tup = :(begin t = (zeros(4), 1.0); z = zeros(4); v = 2 .* x; for i in 1:3; z = v; v[i] += 1.0; if i == 1; t = (v, 2.0); end; end; sum(t[1]) + z[1] end),
    col = A(:(for j in 1:2; c = view(A, :, 1); c[j] = 9.0; if j == 1; B = A; end; end), :(sum(B) + c[1])), colb = A(:(for j in 1:2; c = view(A, :, 1); c[j] = 9.0; if j == 1; d = c; end; end), :(sum(d) + 10sum(A))),
    mat = A(:(for j in 1:2; C = A; A[j, 1] = 7.0; if j == 1; B = A; end; end), :(sum(B) + C[1, 1])), col2 = A(:(for j in 1:2; c = view(A, :, j); c[1] = 9.0; end), :(sum(A) + c[2])), col3 = A(:(for j in 1:2; c = view(A, :, j); d = c; d[1] = 9.0; end), :(sum(A) + c[1])),
    colshift = A(:(for j in 1:2; d = c; c = view(A, :, 1); c[j] = 9.0; end), :(sum(d) + 10sum(A))),
    input = :(begin w = zeros(4); z = zeros(4); for i in 1:3; z = x; x[i] += 1.0; if i == 1; w = x; end; end; sum(w) + z[1] end), input2 = :(begin w = zeros(4); z = zeros(4); v = x; for i in 1:3; z = v; v[i] += 1.0; if i == 1; w = v; end; end; sum(w) + z[1] + x[1] end),
    sl = :(begin w = zeros(4); z = zeros(4); v = x[1:4]; for i in 1:3; z = v; v[i] += 1.0; if i == 1; w = v; end; end; sum(w) + z[1] + x[1] end), inner = :(v5_in(x)),
    prev = :(begin best = zeros(4); last = zeros(4); u = 0.5 .* x; bs = -1.0; for k in 1:4; last = u; u[k] = abs(u[k]) + 1; if bs < 0; best = u; bs = sum(u); end; end; sum(best) + 10sum(last) + bs end),
    shrink = :(begin old = zeros(4); older = zeros(4); u = 0.5 .* x; for k in 1:3; older = old; old = u; for i in 1:4; u[i] = 0.5 * u[i]; end; end; sum(older) + 10sum(old) end),
    head = v(:(s = 0.0), :(for q in v; z = v; v[4] = 0.0; s = 2s + q; end), :(s + z[4])), headi = v(:(for i in eachindex(v); z = v; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), headl = v(:(for i in 1:length(v); z = w; w = v; v[i] += 1.0; end), :(sum(w) + 10sum(z))),
    rot = :(begin c = 5 .* x; b = 3 .* x; a = 2 .* x; for i in 1:4; a, b, c = b, c, a; a[1] += i; end; a[1] + 10b[1] + 100c[1] end), rotf = :(begin t = zeros(4); b = 3 .* x; a = 2 .* x; for i in 1:3; t = a; a = b; b = t; a[1] += i; end; a[1] + 10b[1] + 100t[1] end),
    fresh = :(begin w = zeros(4); z = zeros(4); v = copy(x); for i in 1:3; z = v; v[i] += 1.0; if i == 1; w = v; end; end; sum(w) + z[1] end),
    slice2 = :(begin w = 3 .* x; v = zeros(4); for i in 1:3; w = v; v[1] += 1.0; v = x[1:4]; end; w[1] + 10x[1] end), slice3 = :(begin w = 3 .* x; v = zeros(2); s = 0.0; for i in 1:3; w = v; w[1] += 1.0; s += sum(w); v = x[i:i+1]; end; s + sum(x) end), slice4 = :(begin w = 2 .* x; v = zeros(4); for i in 1:3; w = v; v .+= 1.0; v = view(x, 1:4); end; w[1] + 10x[1] end),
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

runall(bodies, (:H,), :r10v5)
end

error("compare the verdicts with main")
