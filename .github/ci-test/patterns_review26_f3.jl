module R6F3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.1, 1.3, -0.25, 2.7]
bodies = (
    a_guard = :(begin c = pi; t = 0.0; for i in 1:3; if i > 1; t += c * x[i]; end; c = c + 1.0; end; t end),
    b_guard = :(begin c = Float64(pi); t = 0.0; for i in 1:3; if i > 1; t += c * x[i]; end; c = c + 1.0; end; t end),
    a_div = :(begin c = pi; t = 0.0; for i in 1:2; t = x[i] / c; c = 0.7; end; t end),
    b_div = :(begin c = Float64(pi); t = 0.0; for i in 1:2; t = x[i] / c; c = 0.7; end; t end),
    a_dot = :(begin c = pi; t = 0.0; for i in 1:2; t = sum(c .* x); c = 0.7; end; t end),
    b_dot = :(begin c = Float64(pi); t = 0.0; for i in 1:2; t = sum(c .* x); c = 0.7; end; t end),
    a_last = :(begin c = pi; t = 0.0; for i in 1:2; t = c * x[i]; c = 0.7; end; t end),
    a_last3 = :(begin c = pi; t = 0.0; for i in 1:3; t = c * x[i]; c = 0.3 * i; end; t end),
    a_while = :(begin c = pi; t = 0.0; i = 1; while i < 4; t = c * x[i]; c = 0.3 * i; i += 1; end; t end),
    b_while = :(begin c = Float64(pi); t = 0.0; i = 1; while i < 4; t = c * x[i]; c = 0.3 * i; i += 1; end; t end),
    a_log = :(log(2.0, x[4])), a_log3 = :(log(x[4], 3.0)), a_log2 = :(log(2, x[4])),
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

runall(bodies, (:H, :P, :D), :f3)
end

error("compare the verdicts with main")
