module R10u12
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable w_last!(a) = begin a[end] = 0.0; nothing end
@traceable w_nine!(q) = begin q[1] = 9.0; q[2] end
struct U12S; m::Vector{Float64}; n::Float64; end
Base.:-(r::U12S) = U12S(r.m, -r.n)
@traceable w_neg(r) = begin r = -r; w_nine!(r.m); r.m[2] + r.n end
@traceable w_neg2(r) = begin r = -r; r.m[2] + r.n end
bodies = (
    do1 = :(begin v = 2 .* x; w = map(1:2) do k; s = 0.0; for q in v; s = 2s + q; w_last!(v); end; s + k end; sum(w) + v[4] end),
    do2 = :(begin v = 2 .* x; w = map(1:1) do k; s = 0.0; for q in v; s = s + q; v[4] = 0.0; end; s end; w[1] end),
    do3 = :(begin v = 2 .* x; w = [begin s = 0.0; for q in v; s = s + q; w_last!(v); end; s end for k in 1:1]; w[1] end),
    lf = :(begin v = 2 .* x; f() = begin s = 0.0; for q in v; s = s + q; w_last!(v); end; s end; f() end),
    neg = :(begin r = U12S(2 .* x, 1.0); y = w_neg(r); y + r.m[1] end), neg2 = :(begin r = U12S(2 .* x, 1.0); y = w_neg2(r); y + r.m[1] end),
    pip = :(begin rows = [2 .* x, 3 .* x]; y = rows .|> sum .|> abs; y[1] + 10y[2] end), pip1 = :(begin y = x .|> abs .|> sqrt; y[1] + 10y[2] end), pip2 = :(begin rows = [2 .* x, 3 .* x]; y = abs.(sum.(rows)); y[1] + 10y[2] end),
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

runall(bodies, (:P,), :r10u12)
end

error("compare the verdicts with main")
