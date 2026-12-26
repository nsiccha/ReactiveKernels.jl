module R8P2
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r8_grow!(a) = begin push!(a, 3.0); length(a) end
@traceable r8_put!(a, q) = begin a[1] = q; a[2] end
@traceable r8_dot(a, q) = a[1] * q
@traceable r8_use(f, t) = f(t) + 1.0
@traceable r8_rows(rows) = rows[1][2] + length(rows) + sum(rows[end])
bodies = (
    order_a = :(begin v = copy(x); f = t -> r8_nine(v) * t; 10v[1] + f(2.0) end),
    order_b = :(begin v = copy(x); f = t -> r8_nine(v) * t; f(2.0) + f(3.0) + 10v[1] end),
    order_c = :(begin v = copy(x); f = t -> r8_grow!(v) * t; sum(v) + f(2.0) + sum(v) end),
    order_d = :(begin v = copy(x); w = v; f = t -> r8_nine(v) * t; f(2.0) + 10w[1] end),
    order_e = :(begin v = copy(x); f = t -> r8_nine(v) * t; g = t -> f(t) + 1.0; g(2.0) + 10v[1] end),
    order_f = :(begin v = copy(x); f = t -> r8_nine(v) * t; s = 0.0; for i in 1:3; s += f(1.0 * i) + v[1]; end; s end),
    order_g = :(begin v = copy(x); f = t -> r8_nine(v) * t; sum(f(q) for q in x) + 10v[1] end),
    order_h = :(begin v = copy(x); f = t -> r8_nine(v) * t; sum(map(f, x)) + 10v[1] end),
    order_i = :(begin v = copy(x); f = t -> r8_nine(v) * t; r8_use(f, 2.0) + 10v[1] end),
    order_j = :(begin v = copy(x); f = t -> r8_nine(v) * t; r8_use(f, 2.0) end),
    order_k = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; f = t -> r8_nine(view(A, :, 1)) * t; f(2.0) + 10A[1, 1] end),
    order_l = :(begin v = copy(x); f = t -> begin w = v; r8_nine(w) * t; end; f(2.0) + 10v[1] end),
    order_m = :(begin v = copy(x); f = t -> begin v2 = copy(v); r8_nine(v2) * t; end; f(2.0) + 10v[1] end),
    order_n = :(begin o = (; v = copy(x)); f = t -> r8_nine(o.v) * t; f(2.0) + 10o.v[1] end),
    order_o = :(begin v = copy(x); if x[1] > 0.0; v = 3 .* x; end; f = t -> r8_nine(v) * t; f(2.0) + 10v[1] end),
    order_p = :(begin v = copy(x); f = t -> r8_nine(v) * t; u = [f(q) for q in x]; sum(u) + 10v[1] end),
    order_q = :(begin v = copy(x); f = t -> r8_nine(v) * t; u = f.(x); sum(u) + 10v[1] end),
    order_r = :(begin v = copy(x); f = t -> fill!(v, t); f(2.0); sum(v) end),
    order_s = :(begin v = x; f = t -> sum(v) * t; f(2.0) + v[1] end),
    order_t = :(begin v = copy(x); f(t) = r8_nine(v) * t; 10v[1] + f(2.0) + 10v[1] end),
    let_write_h = :(begin v = copy(x); u = let v = v; r8_nine(v); end; v[1] + u end),
    let_twice = :(begin v = copy(x); u = let v = v; let v = v; v[1] = 9.0; end; v[1]; end; v[1] + u end),
    let_twice2 = :(begin v = copy(x); u = let v = 2 .* v; let v = v; v[1] = 9.0; end; v[1]; end; v[1] + u end),
    let_scalar = :(begin a = 2.0; b = let a = a + 1.0; a * x[1]; end; a + b end),
    let_shadow_out = :(begin v = copy(x); u = let v = 2 .* v; v[1] = 9.0; v; end; v[1] = 3.0; v[1] + u[1] + u[2] end),
    let_loop = :(begin v = copy(x); s = 0.0; for i in 1:2; s += let v = v .+ i; v[1] = 9.0; sum(v); end; end; s + v[1] end),
    let_fn = :(begin v = copy(x); f = let v = 2 .* v; t -> sum(v) * t; end; f(2.0) + v[1] end),
    set_fill = :(begin v = copy(x); u = v; fill!(v, (v = 5 .* x; 2.0)); u[1] + 10v[1] end),
    set_copy = :(begin v = copy(x); u = v; copyto!(v, (v = 5 .* x; 2 .* x)); u[1] + 10v[1] end),
    set_help = :(begin v = copy(x); u = v; r8_put!(v, (v = 5 .* x; 2.0)); u[1] + 10v[1] end),
    set_read = :(begin v = copy(x); u = r8_dot(v, (v = 5 .* x; 2.0)); u + 10v[1] end),
    set_other = :(begin v = copy(x); u = r8_put!(v, (w = 5 .* x; 2.0)); u + 10v[1] + w[1] end),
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

runall(bodies, (:H, :D), :r8b)
end

error("compare the verdicts with main")
