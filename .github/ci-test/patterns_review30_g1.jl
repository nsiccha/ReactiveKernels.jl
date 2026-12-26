module R9g1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable g1_zero!(a) = begin a[end] = 0.0; nothing end
@traceable g1_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable g1_id(a) = a
@traceable g1_scale!(a, c) = begin for i in 1:length(a); a[i] = a[i] * c; end; a end
bodies = (
    natural = :(begin out = Float64[]; v = 2 .* x; for i in 1:length(v); if v[i] < 1; v = copy(v); v[i] = 1.0; end; push!(out, v[i]); end; sum(out) + sum(v) end),
    naturaln = :(begin out = Float64[]; v = 2 .* x; n = length(v); for i in 1:n; if v[i] < 1; v = copy(v); v[i] = 1.0; end; push!(out, v[i]); end; sum(out) + sum(v) end),
    trace = :(begin trace = Float64[]; y = 1.0 .* x; for i in 1:length(y); if sum(y) > 1; y = 0.5 .* y; end; g1_scale!(y, 0.9); push!(trace, sum(y)); end; sum(trace) end),
    tracen = :(begin trace = Float64[]; y = 1.0 .* x; n = length(y); for i in 1:n; if sum(y) > 1; y = 0.5 .* y; end; g1_scale!(y, 0.9); push!(trace, sum(y)); end; sum(trace) end),
    dev = :(begin rows = [2 .* x, 3 .* x]; y = g1_dev.(rows); y[1] + 10y[2] end),
    devc = :(begin rows = [2 .* x, 3 .* x]; y = [g1_dev(r) for r in rows]; y[1] + 10y[2] end),
    same = :(begin out = Float64[]; v = 2 .* x; for q in v; v = g1_id(v); push!(out, q); g1_zero!(v); end; sum(out) end),
    grow = :(begin v = Float64[]; push!(v, x[1]); w = push!(g1_id(v), 3.0); sum(w) + 10length(v) end),
    zips = :(begin v = 2 .* x; z = zip(3 .* x, v); v[1] = 9.0; sum(p * q for (p, q) in z) end),
    zipc = :(begin v = copy(x); z = zip(3 .* x, v); v[1] = 9.0; sum(p * q for (p, q) in z) end),
)
for n in (3, 6, 9, 11), write in (false, true)
    b = Any[:(s = 0.0)]; append!(b, Any[:($(Symbol(:a, i)) = $i .* x[1:2]) for i in 1:n])
    inner = :(s = 0.5s + 1)
    for i in n:-1:1
        a = Symbol(:a, i); q = Symbol(:q, i)
        inner = write ? :(for $q in $a; s = 0.5s + $q; $inner; g1_zero!($a); end) : :(for $q in $a; s = 0.5s + $q; $inner; end)
    end
    body = Expr(:block, :(h = Float64[]), :(push!(h, 0.0)), b..., inner, :(s + h[1]))
    f = Symbol(:g1t_, n, write)
    Core.eval(@__MODULE__, :(@traceable $f(x) = $body))
    k = Core.eval(@__MODULE__, :(@kernel $(Symbol(:kg1t_, n, write))(s::Float64, x::V) = begin q = $f(x); total = s * q end))
    t = @elapsed src = string(jax_source(k; have = (:s, :x), want = :total, data = (:x,)))
    println("depth ", n, write ? " writing" : " reading", ": ", round(t; digits = 2), " s, ", length(src), " characters")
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

runall(bodies, (:P,), :r9g1)
end

error("compare the verdicts with main")
