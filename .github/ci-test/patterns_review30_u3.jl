module R10u3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u3_nine!(a) = begin a[1] = 9.0; nothing end
@traceable u3_last!(a) = begin a[end] = 0.0; nothing end
@traceable u3_setm!(A) = begin A[1, 2] = 9.0; nothing end
@traceable u3_same(a) = a
@traceable u3_pair!(v, w) = begin s = 0.0; for (p, q) in zip(v, w); u3_last!(w); s = 2s + p + q; end; s end
@traceable u3_put!(rows) = begin rows[2] = [1.0, 2.0]; nothing end
@traceable u3_run(f, v) = begin s = 0.0; for q in v; f(v); s = 2s + q; end; s end
@traceable u3_run2(f, v) = begin s = 0.0; for q in v; v = copy(v); f(v); s = 2s + q; end; s end
bodies = (
    twice = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; u3_last!(v); end; for q in v; s = 2s + q; v = v .+ 1; u3_last!(v); end; s + sum(v) end),
    twice2 = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = v .+ 1; u3_last!(v); end; for q in v; s = 2s + q; u3_nine!(v); u3_last!(v); end; s + sum(v) end),
    ident = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = identity.(v); u3_last!(v); end; s + v[4] end),
    floatd = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = float.(v); u3_last!(v); end; s + v[4] end),
    firstn = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = first(v, 4); u3_last!(v); end; s + v[4] end),
    vectd = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = Vector(v); u3_last!(v); end; s + v[4] end),
    vcatd = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = vcat(v); u3_last!(v); end; s + v[4] end),
    trans = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in A; s = 0.5s + q; A = copy(A'); u3_setm!(A); end; s + A[2, 1] end),
    adj = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in A; s = 0.5s + q; A = Matrix(A'); u3_setm!(A); end; s + A[2, 1] end),
    veca = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in vec(A); s = 0.5s + q; u3_setm!(A); end; s end),
    veca2 = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; v = vec(A); for q in v; s = 0.5s + q; u3_setm!(A); end; s end),
    rowh = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in A[1, :]; s = 0.5s + q; u3_setm!(A); end; s + A[1, 2] end),
    rowh2 = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in A[1, :]; s = 0.5s + q; A[1, 2] = 7.0; end; s + A[1, 2] end),
    rowv = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in view(A, 1, :); s = 0.5s + q; u3_setm!(A); end; s + A[1, 2] end),
    slicehead = :(begin v = 2 .* x; s = 0.0; for q in v[2:end]; s = 2s + q; u3_last!(v); end; s end),
    slicehead2 = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v[2:4]); s = 2s + i * q; u3_last!(v); end; s + v[4] end),
    viewhead = :(begin v = 2 .* x; s = 0.0; for q in view(v, 2:4); s = 2s + q; u3_last!(v); end; s end),
    viewhead2 = :(begin v = 2 .* x; s = 0.0; for q in @view v[2:4]; s = 2s + q; u3_last!(v); end; s end),
    dothead = :(begin v = 2 .* x; s = 0.0; for q in identity.(v); s = 2s + q; u3_last!(v); end; s end),
    dothead2 = :(begin v = 2 .* x; s = 0.0; for q in float.(v); s = 2s + q; v[4] = 0.0; end; s end),
    revhead = :(begin v = 2 .* x; s = 0.0; for q in reverse(v); s = 2s + q; u3_nine!(v); end; s end),
    copyhead = :(begin v = 2 .* x; s = 0.0; for q in copy(v); s = 2s + q; u3_last!(v); end; s end),
    condhead = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in (x[1] > 0 ? v : w); s = 2s + q; u3_last!(v); end; s end),
    callhead = :(begin v = 2 .* x; s = 0.0; for q in u3_same(v); s = 2s + q; u3_last!(v); end; s end),
    callhead2 = :(begin v = 2 .* x; s = 0.0; for q in u3_same(v); s = 2s + q; v = v .+ 1; u3_last!(v); end; s end),
    tuplehead = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in (v, w); s = 2s + q[4]; u3_last!(w); end; s + v[4] + w[4] end),
    tuplehead2 = :(begin v = 2 .* x; w = 3 .* x; for q in (v, w); u3_last!(q); end; v[4] + w[4] + v[1] end),
    listhead = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in [v, w]; s = 2s + q[4]; u3_last!(w); end; s + v[4] + w[4] end),
    rechead = :(begin r = (a = 2 .* x, n = 1.0); s = 0.0; for q in r.a; s = 2s + q; u3_last!(r.a); end; s + r.a[4] end),
    dicthead = :(begin d = Dict(1 => 2 .* x, 2 => 3 .* x); s = 0.0; for (k, q) in d; u3_last!(q); s += k; end; s + d[1][4] + d[2][1] end),
    closin = :(begin v = 2 .* x; s = 0.0; for q in v; g = () -> u3_last!(v); g(); s = 2s + q; end; s end),
    closout = :(begin v = 2 .* x; s = 0.0; f!(t) = (v[4] = t; nothing); for q in v; f!(s); s = 2s + q; end; s end),
    closnew = :(begin v = 2 .* x; s = 0.0; for q in v; v = copy(v); f!(t) = (v[4] = t; nothing); f!(s); s = 2s + q; end; s + v[4] end),
    doin = :(begin v = 2 .* x; s = 0.0; for q in v; foreach(1:2) do i; v[i + 2] += 1.0; end; s = 2s + q; end; s end),
    mapin = :(begin v = 2 .* x; s = 0.0; for q in v; t = map(p -> (u3_last!(v); p), x); s = 2s + q + t[1]; end; s end),
    mapinnew = :(begin v = 2 .* x; s = 0.0; for q in v; v = v .+ 1; t = map(p -> (u3_last!(v); p), x); s = 2s + q + t[1]; end; s + v[1] end),
    compin = :(begin v = 2 .* x; s = 0.0; for q in v; t = [(v[4] = p; p) for p in x]; s = 2s + q + sum(t); end; s end),
    compinnew = :(begin v = 2 .* x; s = 0.0; for q in v; v = copy(v); t = [(v[4] = p; p) for p in x]; s = 2s + q + sum(t); end; s + v[4] end),
    whilein = :(begin v = 2 .* x; s = 0.0; for q in v; k = 0; while k < 2; k += 1; v = v .+ 1; u3_last!(v); end; s = 2s + q + v[1]; end; s end),
    whilein2 = :(begin v = 2 .* x; s = 0.0; for q in v; k = 0; while k < 2; k += 1; u3_last!(v); v = v .+ 1; end; s = 2s + q + v[1]; end; s end),
    inwhile = :(begin v = 2 .* x; s = 0.0; k = 0; while k < 3; k += 1; for q in v; s = 0.5s + q; u3_last!(v); end; v = v .+ 1; end; s end),
    inwhile2 = :(begin v = 2 .* x; s = 0.0; k = 0; while k < 3; k += 1; for q in v; s = 0.5s + q; u3_last!(v); end; v = x[1:4]; end; s + x[4] + v[4] end),
    unsafe = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; s = 2s + q; u3_last!(v); v = w; end; s + w[4] end),
    unsafe2 = :(begin v = 2 .* x; for i in 1:2; u3_last!(v); v = x[1:end]; end; x[4] + 10v[4] end),
    unsafe3 = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; u3_last!(v); v = x[1:end]; end; s + x[4] + 10v[4] end),
    same2 = :(begin v = 2 .* x; s = 0.0; for p in v, q in v; s = 0.5s + p * q; u3_last!(v); end; s end),
    same3 = :(begin v = 2 .* x; s = 0.0; for p in v; for q in v; v = v .+ 1; u3_last!(v); s = 0.5s + p * q; end; end; s + v[1] end),
    same4 = :(begin v = 2 .* x; s = 0.0; for p in v; v = v .+ 1; for q in v; u3_last!(v); s = 0.5s + p * q; end; end; s + v[1] end),
    zipself = :(begin v = 2 .* x; s = 0.0; for (p, q) in zip(v, v[2:end]); s = 2s + q - p; u3_last!(v); end; s end),
    dephead = :(begin v = 2 .* x; s = 0.0; for p in v, q in [p, v[4]]; s = 0.5s + p * q; u3_last!(v); end; s end),
    brk = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = copy(v); u3_last!(v); q > 2 && break; end; s + v[4] end),
    cont = :(begin v = 2 .* x; s = 0.0; for q in v; if q < 2; v = copy(v); continue; end; u3_last!(v); s = 2s + q; end; s + v[4] end),
    pairc = :(begin v = 2 .* x; y = u3_pair!(v, v); y + v[4] end), pairc2 = :(begin v = 2 .* x; w = 3 .* x; y = u3_pair!(v, w); y + v[4] + w[4] end),
    letv = :(begin v = 2 .* x; s = 0.0; for q in v; let v = copy(v); u3_last!(v); s += v[1] + v[4]; end; s = 2s + q; end; s + v[4] end),
    letn = :(begin v = 2 .* x; s = 0.0; for q in v; let u = v .+ 1; u3_last!(u); s += u[1] + u[4]; end; s = 2s + q; end; s + v[4] end),
    shadowf = :(begin v = 2 .* x; s = 0.0; for q in v; f = v -> begin v[1] = 5.0; v[2] end; s = 2s + q + f(copy(v)); end; s + v[1] end),
    ints = :(begin v = [1, 2, 3, 4]; s = 0; for q in v; s = 2s + q; v = v .* 1; v[4] = 0; end; s + v[4] + x[1] end),
    f32 = :(begin v = Float32[1, 2, 3, 4]; s = 0f0; for q in v; s = 2s + q; u3_last!(v); end; Float64(s) + x[1] end),
    mat = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; s = 0.0; for q in A; s = 0.5s + q; u3_setm!(A); end; s end),
    matcol = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; s = 0.0; for j in axes(A, 2); for q in A[:, j]; s = 0.5s + q; u3_setm!(A); end; end; s end),
    matcols = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; s = 0.0; for c in eachcol(A); s = 0.5s + c[1]; u3_setm!(A); end; s end),
    matcols2 = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; s = 0.0; for c in eachcol(A); A = 2 .* A; u3_setm!(A); s = 0.5s + c[1]; end; s + A[1, 2] end),
    matcols3 = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; for c in eachcol(A); u3_last!(c); end; sum(A) + A[2, 2] end),
    matrows = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; for r in eachrow(A); r[1] = 5.0; end; sum(A) + A[2, 1] end),
    slot = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; rows[2] = 5 .* x; s = 2s + r[1]; end; s end),
    slotf = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; u3_put!(rows); s = 2s + r[1]; end; s end),
    slotnew = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; rows = copy(rows); u3_put!(rows); s = 2s + r[1]; end; s + rows[2][1] end),
    state = :(begin st = (v = 2 .* x, n = 0); s = 0.0; for q in st.v; st = (v = st.v .+ 1, n = st.n + 1); s = 2s + q + st.v[1]; end; s + st.n end),
    given = :(begin v = 2 .* x; y = u3_run(u3_last!, v); y + v[4] end), givenn = :(begin v = 2 .* x; y = u3_run2(u3_last!, v); y + v[4] end),
    givenl = :(begin v = 2 .* x; y = u3_run(a -> (a[4] = 0.0; nothing), v); y + v[4] end),
    late = :(begin u = 3 .* x; v = 2 .* x; s = 0.0; for q in v; v = v .+ 1; u = v; u3_nine!(v); s = 2s + u[1] + q; end; s end),
    late2 = :(begin v = 2 .* x; s = 0.0; for q in v; w = v; v = v .+ 1; u3_last!(w); s = 2s + v[4] + q; end; s end),
    late3 = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; v, w = w, v; u3_last!(v); s = 2s + q; end; s + v[4] + w[4] end),
    listv = :(begin v = Float64[]; for q in x; push!(v, 2q); end; s = 0.0; for q in v; s = 2s + q; v = copy(v); u3_last!(v); end; s + v[4] end),
    listv2 = :(begin v = Float64[]; for q in x; push!(v, 2q); end; s = 0.0; for q in v; s = 2s + q; u3_last!(v); end; s + v[4] end),
    listv3 = :(begin v = Float64[]; for q in x; push!(v, 2q); end; s = 0.0; for q in v; s = 2s + q; v = v[1:4]; push!(v, 1.0); u3_last!(v); end; s + sum(v) end),
    bools = :(begin v = [true, false, true]; n = 0; for q in v; n = 2n + q; v[3] = false; end; n + x[1] end),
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

runall(bodies, (:H, :P), :r10u3)
end

error("compare the verdicts with main")
