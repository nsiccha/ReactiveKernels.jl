module R10v1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable v1_same(a) = a
@traceable v1_bump!(v, i) = begin v[i] += 1.0; nothing end
@traceable v1_kept!(a) = begin w = zeros(4); z = zeros(4); for i in 1:3; z = a; a[i] += 1.0; i == 1 && (w = a); end; sum(w) + z[1] end
@traceable v1_new!(a) = begin w = zeros(4); for i in 1:3; w = a .+ 1; a = w; a[i] += 1.0; end; sum(a) + 10w[2] end
@traceable v1_late!(a) = begin w = zeros(4); for i in 1:3; if i > 1; w = a .+ 1; a = w; end; a[i] += 1.0; end; sum(a) + 10w[2] end
@traceable v1_mid!(a) = begin w = zeros(4); for i in 1:3; a[i] += 1.0; w = a .+ 1; a = w; end; sum(a) + 10w[2] end
@traceable v1_shift!(a) = begin u = zeros(4); w = zeros(4); for i in 1:3; u = w; w = a; a[i] += 1.0; end; sum(u) + 10sum(w) end
v(parts...) = Expr(:block, :(v = 2 .* x), :(w = zeros(4)), :(z = zeros(4)), parts...)
A(parts...) = Expr(:block, :(A = [x[i] * j for i in 1:4, j in 1:2]), parts...)
bodies = (
    shift = v(:(for i in 1:3; z = w; w = v; v[i] += 1.0; end), :(sum(z) + 10sum(w))), shiftb = v(:(for i in 1:3; z = w; w = v; v1_bump!(v, i); end), :(sum(z) + 10sum(w))),
    shiftlate = v(:(for i in 1:3; v[i] += 1.0; z = w; w = v; end), :(sum(z) + 10sum(w))),
    kept = v(:(for i in 1:3; z = v; v[i] += 1.0; i == 1 && (w = v); end), :(sum(w) + z[1])), keptif = v(:(for i in 1:3; z = v; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptb = v(:(for i in 1:3; z = v; v1_bump!(v, i); if i == 1; w = v; end; end), :(sum(w) + z[1])), keptdot = v(:(for i in 1:3; z = v; v .+= i; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptview = v(:(for i in 1:3; z = view(v, 1:2); v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), keptsame = v(:(for i in 1:3; z = v1_same(v); v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])),
    keptnoz = v(:(for i in 1:3; v[i] += 1.0; if i == 1; w = v; end; end), :(sum(w) + z[1])), keptold = v(:(for i in 1:3; if i == 1; w = v; end; v[i] += 1.0; end), :(sum(w) + z[1])),
    cont = v(:(for i in 1:3; if i == 1; w = v; continue; end; z = v; v[i] += 1.0; end), :(sum(w) + z[1])), brk = v(:(for i in 1:3; z = v; v[i] += 1.0; i == 2 && break; w = v; end), :(sum(w) + 10sum(z))),
    brk2 = v(:(for i in 1:3; w = v; i == 2 && break; v[i] += 1.0; end), :(sum(w) + 10sum(v))),
    whil = v(:(i = 0), :(while i < 3; i += 1; z = v; v[i] += 1.0; i == 1 && (w = v); end), :(sum(w) + z[1])),
    nest = v(:(for i in 1:2; z = v; for j in 1:2; v[j] += 1.0; end; i == 1 && (w = v); end), :(sum(w) + z[1])), nest2 = v(:(for i in 1:2; for j in 1:2; z = v; v[j] += 1.0; end; i == 1 && (w = v); end), :(sum(w) + z[1])),
    nest3 = v(:(for i in 1:2; for j in 1:2; z = v; v[j] += 1.0; j == 1 && (w = v); end; end), :(sum(w) + z[1])),
    listz = v(:(l = Vector{Float64}[]), :(for i in 1:3; z = v; v[i] += 1.0; push!(l, v); end), :(sum(l[1]) + z[1])), list = v(:(l = Vector{Float64}[]), :(for i in 1:3; v[i] += 1.0; push!(l, v); end), :(sum(l[1]) + z[1])),
    tup = v(:(t = (zeros(4), 1.0)), :(for i in 1:3; z = v; v[i] += 1.0; i == 1 && (t = (v, 2.0)); end), :(sum(t[1]) + z[1])),
    slice = :(begin v = zeros(4); w = 3 .* x; for i in 1:3; w = v; v[1] += 1.0; v = x[1:4]; end; w[1] + 10x[1] end), slicem = A(:(v = zeros(4)), :(w = 3 .* x), :(for j in 1:2; w = v; v[1] += 1.0; v = A[:, 1]; end), :(w[1] + 10sum(A))),
    slice2 = :(begin v = zeros(4); w = 3 .* x; for i in 1:3; w = v .+ 0; v = w; v[1] += 1.0; v = x[1:4]; end; w[1] + 10x[1] end),
    col = A(:(c = zeros(4)), :(B = zeros(4, 2)), :(for j in 1:2; c = view(A, :, 1); c[j] = 9.0; j == 1 && (B = A); end), :(sum(B) + c[1])), colb = A(:(c = zeros(4)), :(d = zeros(4)), :(for j in 1:2; c = view(A, :, 1); c[j] = 9.0; j == 1 && (d = c); end), :(sum(d) + 10sum(A))),
    mat = A(:(B = zeros(4, 2)), :(C = B), :(for j in 1:2; C = A; A[j, 1] = 7.0; j == 1 && (B = A); end), :(sum(B) + C[1, 1])), col2 = A(:(c = zeros(4)), :(for j in 1:2; c = view(A, :, j); c[1] = 9.0; end), :(sum(A) + c[2])),
    input = :(begin w = zeros(4); z = zeros(4); for i in 1:3; z = x; x[i] += 1.0; i == 1 && (w = x); end; sum(w) + z[1] end), input2 = :(begin v = x; w = zeros(4); for i in 1:3; w = v .+ 1; v = w; v[i] += 1.0; end; sum(v) + 10w[2] + x[1] end),
    arg = v(:(y = v1_kept!(v)), :(y + 10sum(v))), argnew = v(:(y = v1_new!(v)), :(y + 10sum(v))), arglate = v(:(y = v1_late!(v)), :(y + 10sum(v))), argmid = v(:(y = v1_mid!(v)), :(y + 10sum(v))), argshift = v(:(y = v1_shift!(v)), :(y + 10sum(v))),
    fresh = :(begin v = copy(x); w = zeros(4); z = zeros(4); for i in 1:3; z = v; v[i] += 1.0; i == 1 && (w = v); end; sum(w) + z[1] end),
    rot = :(begin a = 2 .* x; b = 3 .* x; c = 5 .* x; for i in 1:4; a, b, c = b, c, a; a[1] += i; end; a[1] + 10b[1] + 100c[1] end), rotf = :(begin a = 2 .* x; b = 3 .* x; t = a; for i in 1:3; t = a; a = b; b = t; a[1] += i; end; a[1] + 10b[1] + 100t[1] end),
    head = v(:(s = 0.0), :(for q in v; z = v; v[4] = 0.0; s = 2s + q; end), :(s + z[4])), headi = v(:(for i in eachindex(v); z = v; v[i] += 1.0; i == 1 && (w = v); end), :(sum(w) + z[1])),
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

runall(bodies, (:H, :P), :r10v1)
end

error("compare the verdicts with main")
