module R11s1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable s1_zero!(a) = begin a[end] = 0.0; nothing end
@traceable s1_first!(a, c) = begin a[1] = c; nothing end
@traceable s1_same(a) = a
@traceable s1_grow!(a) = begin push!(a, 1.0); nothing end
@traceable s1_row!(rows) = begin rows[1][1] = 7.0; nothing end
bodies = (
    # Julia copies: a store through the new array does not reach the looped one
    slice = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = v[1:end]; s1_zero!(v); end; s + v[1] end),
    colon = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = v[:]; s1_zero!(v); end; s + v[1] end),
    collected = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = collect(v); s1_zero!(v); end; s + v[1] end),
    shorter = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); s = 2s + q; v = v[1:4]; s1_first!(v, 9.0); v[4] = 8.0; end; s + v[1] end),
    permuted = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = v[[1, 2, 3, 4]]; s1_zero!(v); end; s + v[1] end),
    reversed = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = reverse(v); s1_zero!(v); end; s + v[1] end),
    column = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for q in A; s = 0.5s + q; c = A[:, 2]; s1_zero!(c); s += c[1]; end; s end),
    trans = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; s = 0.0; for q in A; s = 0.5s + q; A = permutedims(A); A[2, 2] = 0.0; end; s end),
    # Julia shares
    viewed = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; w = view(v, 3:4); s1_zero!(w); end; s + v[4] end),
    reshaped = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = reshape(v, 4); s1_zero!(v); end; s + v[1] end),
    floated = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = float(v); s1_zero!(v); end; s + v[1] end),
    same = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = s1_same(v); s1_zero!(v); end; s + v[1] end),
    either = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = q > 2 ? 3 .* v : v; s1_zero!(v); end; s + v[1] end),
    inlet = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = let u = v; u; end; s1_zero!(v); end; s + v[1] end),
    # the array of a pass before, and nesting
    twolevel = :(begin v = 2 .* x; s = 0.0; for q in v; for p in v; s = 0.5s + p * q; s1_zero!(v); end; v = v .+ 1; end; s + v[4] end),
    nested = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; for p in w; s = 0.5s + p * q; v = s1_same(v); s1_zero!(v); w = copy(w); w[1] += 1; end; end; s + v[4] + w[1] end),
    grown = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; if length(v) < 7; s1_grow!(v); end; end; s + 10length(v) end),
    grownnew = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; v = copy(v); s1_grow!(v); end; s + 10length(v) end),
    grownnest = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; for p in w; s += p * q; length(w) < 6 && s1_grow!(w); end; length(v) < 6 && s1_grow!(v); end; s + 10length(v) + length(w) end),
    rowsdeep = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 0.5s + r[1]; s1_row!(rows); end; s + rows[1][1] end),
    rowsnew = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 0.5s + r[1]; rows = [copy(q) for q in rows]; s1_row!(rows); end; s + rows[1][1] end),
    rowsshallow = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 0.5s + r[1]; rows = copy(rows); s1_row!(rows); end; s + rows[1][1] end),
    argument = :(begin s = 0.0; w = x; for q in w; s = 2s + q; w = copy(w); s1_zero!(w); end; s + x[4] + w[4] end),
    left = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; if q > 2; v = copy(v); s1_first!(v, 1.0); break; end; s1_zero!(v); end; s + v[1] + v[4] end),
    whiled = :(begin v = 2 .* x; s = 0.0; k = 0; for q in v; while k < 2; k += 1; v = s1_same(v); s1_zero!(v); end; s = 2s + q; end; s + v[4] end),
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

runall(bodies, (:H,), :r11s1)
end

error("compare the verdicts with main")
