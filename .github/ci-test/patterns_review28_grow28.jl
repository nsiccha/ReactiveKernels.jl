module G28
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable g28_push!(v) = begin push!(v, 1.0); nothing end
@traceable g28_own!(v, c) = begin if c; v = copy(v); end; g28_push!(v); v[1] = 9.0; nothing end
@traceable g28_own2!(v, c) = begin if c; v = 2 .* v; end; push!(v, 3.0); v[2] = 7.0; length(v) end
@traceable g28_after!(v, c) = begin push!(v, 3.0); if c; v = 2 .* v; end; push!(v, 4.0); v[2] = 7.0; sum(v) end
@traceable g28_loop!(v, c) = begin for i in 1:2; if i == 2 && c; v = copy(v); end; push!(v, 1.0 * i); end; sum(v) end
@traceable g28_vec!(v, c) = begin if c; v = vec(v); end; push!(v, 1.0); sum(v) end
const bodies = (;
 own = :(begin v, w = 1.0 * x, 2.0 * x; g28_own!(v, x[1] > 0); g28_own!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) end),
 own2 = :(begin v, w = 1.0 * x, 2.0 * x; a = g28_own2!(v, x[1] > 0); b = g28_own2!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) + a + 100b end),
 after = :(begin v, w = 1.0 * x, 2.0 * x; a = g28_after!(v, x[1] > 0); b = g28_after!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) + a + 100b end),
 loop = :(begin v, w = 1.0 * x, 2.0 * x; a = g28_loop!(v, x[1] > 0); b = g28_loop!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) + a + 100b end),
 vec = :(begin v, w = 1.0 * x, 2.0 * x; a = g28_vec!(v, x[1] > 0); b = g28_vec!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) + a + 100b end),
 held = :(begin v = 1.0 * x; r = [v, 2 .* x]; g28_own!(v, x[1] < 0); sum(r[1]) end),
 other = :(begin v = 1.0 * x; u = v; g28_own!(v, x[1] < 0); sum(u) + length(v) end))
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

runall(bodies, (:H, :P), :g28x)
end

error("compare the verdicts with main")
