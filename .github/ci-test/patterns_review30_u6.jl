module R10u6
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u6_last!(a) = begin a[end] = 0.0; nothing end
@traceable u6_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable u6_grow!(a) = begin push!(a, 1.0); nothing end
@traceable u6_row!(rows) = begin rows[1][1] = 7.0; nothing end
@traceable u6_id(q) = q
bodies = (
    # a loop whose copy of the kind comes from a branch, a closure, a while
    inif = :(begin v = 2 .* x; s = 0.0; if x[1] > 0; for q in v; s = 2s + q; v = v .+ 1; u6_last!(v); end; else; for q in v; u6_last!(v); end; end; s + v[4] end),
    inand = :(begin v = 2 .* x; s = 0.0; for q in v; q > 0 && u6_last!(v); s = 2s + q; end; s + v[4] end),
    inand2 = :(begin v = 2 .* x; s = 0.0; for q in v; q > 0 && (v = v .+ 1; u6_last!(v)); s = 2s + q; end; s + v[4] end),
    inor = :(begin v = 2 .* x; s = 0.0; for q in v; q < 0 || (v = copy(v); u6_last!(v)); s = 2s + q; end; s + v[4] end),
    intern = :(begin v = 2 .* x; s = 0.0; for q in v; t = q > 1 ? (u6_last!(v); 1.0) : 2.0; s = 2s + q * t; end; s + v[4] end),
    indo = :(begin v = 2 .* x; w = map(1:2) do k; s = 0.0; u = copy(v); for q in u; s = 2s + q; u = u .+ 1; u6_last!(u); end; s + u[4] + k end; sum(w) + v[4] end),
    indo2 = :(begin v = 2 .* x; w = map(1:2) do k; s = 0.0; for q in v; s = 2s + q; u6_last!(v); end; s + k end; sum(w) + v[4] end),
    inlocal = :(begin v = 2 .* x; g(u) = begin s = 0.0; for q in u; s = 2s + q; u6_last!(u); end; s end; y = g(v); y + v[4] end),
    inlocal2 = :(begin v = 2 .* x; g(u) = begin s = 0.0; for q in u; s = 2s + q; u = u .+ 1; u6_last!(u); end; s end; y = g(v); y + v[4] end),
    inlocal3 = :(begin v = 2 .* x; g() = begin s = 0.0; for q in v; s = 2s + q; u6_last!(v); end; s end; y = g(); y + v[4] end),
    incomp = :(begin v = 2 .* x; w = [begin s = 0.0; u = k .* v; for q in u; s = 2s + q; u6_last!(u); end; s end for k in 1:2]; sum(w) + v[4] end),
    names2 = :(begin v = 2 .* x; w = v; s = 0.0; for q in w; s = 2s + q; v = v .+ 1; u6_last!(v); end; s + w[4] + v[1] end),
    names3 = :(begin v = 2 .* x; w = v; s = 0.0; for q in v; s = 2s + q; u6_last!(w); w = w .+ 1; end; s + v[4] + w[1] end),
    names4 = :(begin v = 2 .* x; w = v; s = 0.0; for (p, q) in zip(v, w); s = 2s + p * q; w = w[1:4]; u6_last!(w); end; s + v[4] + w[1] end),
    names5 = :(begin v = 2 .* x; w = v[1:4]; s = 0.0; for q in v; s = 2s + q; u6_last!(w); end; s + v[4] + w[4] end),
    names6 = :(begin v = 2 .* x; w = v[1:4]; s = 0.0; for q in w; s = 2s + q; u6_last!(v); end; s + v[4] + w[4] end),
    names7 = :(begin v = 2 .* x; s = 0.0; for q in v; w = v[1:4]; u6_last!(w); s = 2s + q + w[1]; v[1] = 3.0; end; s + v[4] end),
    names8 = :(begin v = x; s = 0.0; for q in v; s = 2s + q; v = v[1:4]; u6_last!(v); end; s + v[4] + x[4] end),
    names9 = :(begin v = x; w = v[1:4]; s = 0.0; for q in w; s = 2s + q; u6_last!(w); end; s + v[4] + x[4] end),
    names10 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; v = A[:, 1]; s = 0.0; for q in v; s = 2s + q; v = A[:, 2]; u6_last!(v); end; s + v[1] + sum(A) end),
    names11 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; v = view(A, :, 1); s = 0.0; for q in v; s = 2s + q; u6_last!(v); v = view(A, :, 2); end; s + sum(A) end),
    names12 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; v = view(A, :, 1); s = 0.0; for q in v; s = 2s + q; v = v .+ 1; u6_last!(v); end; s + sum(A) + v[1] end),
    rows1 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; rows = [q .+ 1 for q in rows]; u6_row!(rows); end; s + rows[1][1] + rows[2][1] end),
    rows2 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; r = r .+ 1; u6_last!(r); s = 2s + sum(r); end; s + rows[1][4] end),
    rows3 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; u6_last!(r); r = r .+ 1; s = 2s + sum(r); end; s + rows[1][4] end),
    rows4 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for (i, r) in enumerate(rows); rows[i] = r .+ 1; u6_last!(rows[i]); s = 2s + sum(r); end; s + rows[1][4] + rows[1][1] end),
    rows5 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; for q in r; s = 0.5s + q; r = r .* 2; u6_last!(r); end; s += r[1]; end; s + rows[1][4] end),
    rows6 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for i in 1:2; r = rows[i]; for q in r; s = 0.5s + q; u6_last!(r); end; end; s + rows[1][4] end),
    rows7 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for i in 1:2; for q in rows[i]; s = 0.5s + q; end; rows[i] = rows[i] .+ 1; u6_last!(rows[i]); end; s + rows[1][4] + rows[2][1] end),
    dict1 = :(begin d = Dict(1 => 2 .* x, 2 => 3 .* x); s = 0.0; for k in 1:2; for q in d[k]; s = 0.5s + q; end; d[k] = d[k] .+ 1; u6_last!(d[k]); end; s + d[1][4] + d[2][1] end),
    dict2 = :(begin d = Dict(1 => 2 .* x, 2 => 3 .* x); for k in 1:2; v = d[k]; v[1] = k; end; d[1][1] + 10d[2][1] end),
    dict3 = :(begin d = Dict(1 => 2 .* x, 2 => 3 .* x); for (k, v) in d; v .= v .+ k; end; d[1][1] + 10d[2][1] end),
    rec1 = :(begin r = (a = 2 .* x, b = 3 .* x); s = 0.0; for (p, q) in zip(r.a, r.b); s = 0.5s + p * q; end; r = (a = r.a .+ 1, b = r.b); u6_last!(r.a); s + r.a[4] + r.a[1] end),
    tup1 = :(begin t = (2 .* x, 3 .* x); s = 0.0; for a in t; a = 2 .* a; u6_last!(a); s = 0.5s + sum(a); end; s + t[1][4] end),
    tup2 = :(begin a, b = 2 .* x, 3 .* x; for k in 1:3; a, b = b .+ 1, a; u6_last!(a); end; sum(a) + 10sum(b) end),
    grow1 = :(begin v = 2 .* x; for q in 1:2; v = v .+ 1; u6_grow!(v); end; sum(v) + length(v) end),
    grow2 = :(begin v = Float64[]; for q in x; v = vcat(v, q); u6_grow!(v); end; sum(v) + length(v) end),
    grow3 = :(begin v = 2 .* x; s = 0.0; for q in v; w = copy(v); u6_grow!(w); s = 0.5s + length(w) + q; end; s + length(v) end),
    mat1 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for a in A; A = 2 .* A; A[1, 2] = 1.0; s = 0.5s + a; end; s + A[2, 2] end),
    mat2 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for a in A; A[4, 2] = 1.0; A = A[:, :]; s = 0.5s + a; end; s + A[2, 2] end),
    mat3 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for c in eachcol(A); c = copy(c); u6_last!(c); s = 0.5s + sum(c); end; s + A[4, 2] end),
    mat4 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for c in eachcol(A); c = 2 .* c; u6_last!(c); s = 0.5s + sum(c); end; s + A[4, 2] end),
    int1 = :(begin v = [3, 1, 2]; n = 0; for q in v; v = sort(v); v[1] += 1; n = 10n + q; end; n + v[1] + x[1] end),
    f321 = :(begin v = Float32.(x); s = 0f0; for q in v; s = 2s + q; v = v .* 2f0; v[4] = 0f0; end; Float64(s + v[1]) end),
    while1 = :(begin v = 2 .* x; k = 0; while k < 2; k += 1; for (i, q) in enumerate(v); q > 1 && (v = v ./ 2; v[i] = 0.0); end; end; sum(v) end),
    brk2 = :(begin v = 2 .* x; s = 0.0; for p in v; for q in v; v = v .+ 1; u6_last!(v); q > 2 && break; s = 0.5s + p * q; end; p > 2 && break; end; s + v[4] + v[1] end),
    cont2 = :(begin v = 2 .* x; s = 0.0; for q in v; q < 1 && (v = v[1:4]; continue); u6_last!(v); s = 2s + q; end; s + v[4] + v[1] end),
    cont3 = :(begin v = 2 .* x; s = 0.0; for q in v; if q > 1; v = v[1:4]; end; q < 0 && continue; u6_last!(v); s = 2s + q; end; s + v[4] + v[1] end),
    idl = :(begin v = 2 .* x; s = 0.0; for q in v; v = u6_id(v) .+ 0; u6_last!(v); s = 2s + q; end; s + v[4] + v[1] end),
    idl2 = :(begin v = 2 .* x; s = 0.0; for q in v; w = u6_id(v); u6_last!(w); s = 2s + q; end; s + v[4] + v[1] end),
    dotl = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for k in 1:2; y = u6_nine!.(rows); s = 0.5s + sum(y); rows = [r .+ 1 for r in rows]; end; s + rows[1][1] end),
    dotl2 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; y = u6_nine!.(rows); s = 0.5s + sum(y) + r[1]; end; s + rows[1][1] end),
    dotl3 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; rows = [q .+ 1 for q in rows]; y = u6_nine!.(rows); s = 0.5s + sum(y) + r[1]; end; s + rows[1][1] end),
)
for n in (2, 4), kind in (:new, :do, :iff)
    b = Any[:($(Symbol(:a, i)) = $i .* x[1:2]) for i in 1:n]
    local inner = :(s = 0.5s + 1)
    for i in n:-1:1
        a = Symbol(:a, i); q = Symbol(:q, i)
        inner = kind === :new ? :(for $q in $a; s = 0.5s + $q; $inner; $a = $a .+ 1; u6_last!($a); end) :
            kind === :iff ? :(for $q in $a; if $q > 0; s = 0.5s + $q; $inner; $a = $a[1:2]; end; u6_last!($a); end) :
            :(s = 0.5s + sum(map(1:2) do $q; s = 0.0; u = $q .* x[1:2]; for p in u; $inner; u = u .+ 1; u6_last!(u); s += p; end; s end))
    end
    body = Expr(:block, :(h = Float64[]), :(push!(h, 0.0)), :(s = 0.0), b..., inner, :(s + h[1]))
    f = Symbol(:u6t_, n, kind)
    Core.eval(@__MODULE__, :(@traceable $f(x) = $body))
    k = Core.eval(@__MODULE__, :(@kernel $(Symbol(:ku6t_, n, kind))(s::Float64, x::V) = begin q = $f(x); total = s * q end))
    t = @elapsed src = try string(jax_source(k; have = (:s, :x), want = :total, data = (:x,))) catch e; first(sprint(showerror, e), 200) end
    println("depth ", n, " ", kind, ": ", round(t; digits = 2), " s, ", length(src), " characters", length(src) < 210 ? src : "")
    t > 60 && break
end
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

runall(bodies, (:P,), :r10u6)
end

error("compare the verdicts with main")
