module R8P3
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.5, 1.5, -0.25, 2.0]
@traceable r8_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r8_grow!(a) = begin push!(a, 3.0); length(a) end
@traceable r8_put!(a, q) = begin a[1] = q; a[2] end
@traceable r8_dot(a, q) = a[1] * q
@traceable r8_use(f, t) = f(t) + 1.0
@traceable r8_rows(rows) = rows[1][2] + length(rows) + sum(rows[end])
bodies = (
    log_i = :(sum(log.(2f0, x .+ 1))), log_j = :(log(2f0) * x[1]), log_k = :(sum(log(2f0) .* x)), log_l = :(begin b = 2f0; log(b, x[4]) end),
    log_a = :(begin b = 2.0; log(b, x[4]) end), log_b = :(begin b = 2; log(b, x[4]) end), log_c = :(sum(log.(2.0, x .+ 1))), log_d = :(begin b = x[4]; log(b, 3.0) end),
    log_e = :(begin b = x .+ 2; sum(log.(b, x .+ 1)) end), log_f = :(log(x[4], x[2])), log_g = :(log(2, 8) * x[1]), log_h = :(begin b = 2.0; sum(log.(b, x .+ 1)) end),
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

runall(bodies, (:H, :D), :r8c)
end

error("compare the verdicts with main")
