module R12t4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable t4_step(a) = begin b = copy(a); for i in 2:length(a)-1; b[i] = (a[i-1] + a[i+1]) / 2; end; b end
@traceable t4_edge!(a) = begin a[1] = 0.0; a[end] = 1.0; nothing end
bodies = (
    relax = :(begin a = 2 .* x; b = copy(a); for k in 1:3; b = t4_step(a); b[1] = 0.0; a = b; end; sum(a) + 10b[2] end),
    relax2 = :(begin a = 2 .* x; b = copy(a); for k in 1:3; b = t4_step(a); a = b; a[1] = 0.0; end; sum(a) + 10b[2] + b[1] end),
    relax3 = :(begin a = 2 .* x; b = copy(a); for k in 1:3; b = t4_step(a); a = b; t4_edge!(a); end; sum(a) + 10b[2] + b[1] end),
    buffers = :(begin a = 2 .* x; b = zeros(4); for k in 1:3; for i in 1:4; b[i] = a[i] + k; end; a, b = b, a; end; sum(a) + 10sum(b) end),
    buffersw = :(begin a = 2 .* x; b = zeros(4); k = 0; while k < 3; k += 1; for i in 1:4; b[i] = a[i] + k; end; a, b = b, a; end; sum(a) + 10sum(b) end),
    whiled = :(begin v = 2 .* x; w = zeros(4); i = 0; while i < 3; i += 1; w = v .+ 1; v = w; v[i] += 1.0; end; sum(v) + 10w[2] end),
    first = :(begin v = 2 .* x; w = zeros(4); for i in 1:3; v[i] += 1.0; w = v .+ 1; v = w; end; sum(v) + 10w[2] end),
    firstw = :(begin v = 2 .* x; w = v; for i in 1:3; v[i] += 1.0; w = v .+ 1; v = w; end; sum(v) + 10w[2] end),
    old = :(begin v = 2 .* x; o = v; for i in 1:3; o = v; v = v .+ 1; v[i] += 1.0; end; sum(v) + 10o[2] end),
    oldlate = :(begin v = 2 .* x; o = v; for i in 1:3; v[i] += 1.0; o = v; v = v .+ 1; end; sum(v) + 10o[2] end),
    oldnever = :(begin v = 2 .* x; o = v; for i in 1:3; v[i] += 1.0; end; sum(v) + 10o[2] end),
    oldbranch = :(begin v = 2 .* x; o = v; for i in 1:3; if i > 1; v = v .+ 1; end; v[i] += 1.0; end; sum(v) + 10sum(o) end),
    oldbreak = :(begin v = 2 .* x; w = zeros(4); for i in 1:3; w = v .+ 1; v = w; i == 2 && break; v[i] += 1.0; end; sum(v) + 10sum(w) end),
    input = :(begin v = x; w = x; for i in 1:3; w = v .+ 1; v = w; v[i] += 1.0; end; sum(v) + 10w[2] + 100x[1] end),
    inputlate = :(begin v = x; w = x; for i in 1:3; w = v; v = v .+ 1; v[i] += 1.0; end; sum(v) + 10w[2] + 100x[1] end),
    matrix = :(begin A = x * x'; B = A; for j in axes(A, 2); B = A .+ 1; A = B; A[j, 1] = 7.0; end; sum(A) + 10B[2, 1] end),
    matrixold = :(begin A = x * x'; B = A; for j in axes(A, 2); B = A; A = A .+ 1; A[j, 1] = 7.0; end; sum(A) + 10sum(B) end),
    slices = :(begin v = zeros(4); w = v; for i in 1:2; w = x[1:4]; v = w; v[4] = 0.0; end; x[4] + w[4] + v[1] end),
    slices2 = :(begin v = zeros(4); w = v; for i in 1:2; w = v; v = x[1:4]; v[4] = 0.0; end; x[4] + w[4] + v[1] end),
    column = :(begin A = x * x'; v = zeros(4); w = v; for j in 1:3; w = A[:, j]; v = w; v[1] = 0.0; end; sum(A) + 10w[1] + v[2] end),
    condi = :(begin v = 2 .* x; w = v; if x[1] > 0; w = v .+ 1; v = w; v[1] = 0.0; end; sum(v) + 10w[1] end),
    nest = :(begin v = 2 .* x; w = zeros(4); for i in 1:3; for j in 1:2; w = v .+ j; v = w; v[i] += 1.0; end; w = v; end; sum(v) + 10w[2] end),
    compre = :(begin v = 2 .* x; w = v; s = [begin w = v .+ i; w[1] + i end for i in 1:3]; sum(s) + sum(v) end),
    header = :(begin v = 2 .* x; w = v; s = 0.0; for q in v; w = v .+ 1; v = w; v[1] = q; s = 2s + v[2]; end; s + sum(w) end),
    header2 = :(begin v = 2 .* x; w = v; s = 0.0; for q in v; v[4] = 0.0; s = 2s + q; w = v .+ 1; v = w; end; s + sum(w) end),
    header3 = :(begin v = 2 .* x; s = 0.0; for q in v; u = v; u[4] = 0.0; s = 2s + q; end; s + v[4] end),
    header4 = :(begin v = 2 .* x; s = 0.0; for q in v; u = v; t4_edge!(u); s = 2s + q; end; s + v[4] end),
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

runall(bodies, (:H, :P), :r12t4)
end

error("compare the verdicts with main")
