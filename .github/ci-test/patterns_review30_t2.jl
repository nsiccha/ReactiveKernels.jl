module R12t2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable t2_bump!(v, i) = begin v[i] += 1.0; nothing end
@traceable t2_last!(v) = begin v[end] = 0.0; nothing end
@traceable t2_row!(r) = begin r[1][1] = 9.0; nothing end
bodies = (
    plain = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); w = v .+ 1; v = w; v[i] += 1.0; end; sum(v) + 10w[2] end),
    helper = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); w = v .+ 1; v = w; t2_bump!(v, i); end; sum(v) + 10w[2] end),
    other = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); w = v .+ 1; v = w; t2_bump!(w, i); end; sum(v) + 10w[2] end),
    over = :(begin v = 2 .* x; w = zeros(4); s = 0.0; for q in v; s = 2s + q; w = v .+ 1; v = w; t2_last!(v); end; s + sum(v) + 10w[4] end),
    overkeep = :(begin v = 2 .* x; w = v; s = 0.0; for q in v; s = 2s + q; t2_last!(v); end; s + sum(v) + 10w[4] end),
    overkeep2 = :(begin v = 2 .* x; w = v; s = 0.0; for q in v; s = 2s + q; t2_last!(w); end; s + sum(v) + 10w[4] end),
    overcopy = :(begin v = 2 .* x; w = copy(v); s = 0.0; for q in v; s = 2s + q; t2_last!(v); end; s + sum(v) + 10w[4] end),
    fromx = :(begin v = x; s = 0.0; for q in v; s = 2s + q; v = v .+ 1; t2_last!(v); end; s + sum(v) + 10x[4] end),
    fromcopy = :(begin v = copy(x); w = v; s = 0.0; for q in v; s = 2s + q; t2_last!(v); w = v; end; s + sum(v) + 10w[4] end),
    viewed = :(begin v = 2 .* x; w = view(v, 3:4); s = 0.0; for q in v; s = 2s + q; t2_last!(v); end; s + w[2] + 10w[1] end),
    rowlater = :(begin rows = [2 .* x, 3 .* x]; r = rows[1]; s = 0.0; for q in r; s = 2s + q; t2_last!(r); end; s + rows[1][4] + 10r[4] end),
    rowhead = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for q in rows[1]; s = 2s + q; t2_row!(rows); end; s + rows[1][1] end),
    rowkept = :(begin rows = [2 .* x, 3 .* x]; r = rows[2]; s = 0.0; for q in rows; s = 2s + q[1]; t2_last!(r); end; s + rows[2][4] + r[4] end),
    inner = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v), j in 1:length(w); w = v .+ j; v = w; t2_bump!(v, i); end; sum(v) + 10w[2] end),
    swapped = :(begin v = 2 .* x; w = 3 .* x; for i in 1:length(v); v, w = w, v; t2_bump!(v, i); end; sum(v) + 10sum(w) end),
    swappedq = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; s = 2s + q; v, w = w, v; t2_last!(v); end; s + sum(v) + 10sum(w) end),
    branch = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); if i > 2; w = v; end; t2_bump!(v, i); end; sum(v) + 10sum(w) end),
    branch2 = :(begin v = 2 .* x; w = 3 .* x; for i in eachindex(v); if i > 2; v = w; end; v[i] += 1.0; end; sum(v) + 10sum(w) end),
    twice = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); w = v .+ 1; v = w; v[i] += 1.0; end; for i in 1:length(v); w = v .* 2; v = w; t2_bump!(v, i); end; sum(v) + 10w[2] end),
    matrix = :(begin A = x * x'; B = A; for j in axes(A, 2); B = A .+ 1; A = B; A[j, 1] = 7.0; end; sum(A) + 10B[2, 1] end),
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

runall(bodies, (:H, :P, :D), :r12t2)
end

error("compare the verdicts with main")
