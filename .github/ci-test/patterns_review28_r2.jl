module R10B
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r10_bad(q) = q > 100
@traceable r10_note!(a, q) = begin a[1] += 1; q > 100 end
@traceable r10_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r10_maybe(v, c, d) = begin if c > d; v = d .* v; end; v end
@traceable r10_same(v, d) = v
@traceable r10_pick(v, w, c, d) = begin if c > d; v = w; end; v end
@traceable r10_view(v, d) = view(v, 2:3)
bodies = (;
    maybe = :(begin v = copy(x); u = copy(x); w = r10_maybe(v, x[3] - 1, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    maybe_new = :(begin v = copy(x); u = copy(x); w = r10_maybe(v, x[1] + 10, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] + 10w[2] end),
    maybe_tuple = :(begin v = copy(x); u = copy(x); w, t = r10_maybe(v, x[3] - 1, r10_nine!(u)), 2.0; w[1] = 9.0; v[1] + u[1] + t end),
    same = :(begin v = copy(x); u = copy(x); w = r10_same(v, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    same_input = :(begin u = copy(x); w = r10_same(x, r10_nine!(u)); s = w[1]; w[2] + u[1] + s end),
    same_later = :(begin v = copy(x); u = copy(x); w = r10_same(v, r10_nine!(u)); v[1] = 7.0; w[1] + u[1] end),
    same_itself = :(begin v = copy(x); w = r10_same(v, r10_nine!(v)); w[2] = 7.0; w[1] + 10v[2] end),
    renamed = :(begin v = copy(x); w = r10_same(v, (v = 5 .* x; r10_nine!(v))); w[2] = 7.0; w[1] + 10v[2] + 100v[1] end),
    picked = :(begin v = copy(x); u = copy(x); z = 2 .* x; w = r10_pick(v, z, x[3] - 1, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] + 10z[1] end),
    picked2 = :(begin v = copy(x); u = copy(x); z = 2 .* x; w = r10_pick(v, z, x[1] + 10, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] + 10z[1] end),
    viewed = :(begin v = copy(x); u = copy(x); w = r10_view(v, r10_nine!(u)); w[1] = 9.0; v[2] + u[1] end),
    viewed_later = :(begin v = copy(x); u = copy(x); w = r10_view(v, r10_nine!(u)); v[2] = 9.0; w[1] + u[1] end),
    in_loop = :(begin v = copy(x); u = copy(x); for i in 1:3; w = r10_maybe(v, x[i], r10_nine!(u)); w[i] = 9.0; end; sum(v) + u[1] end),
    in_branch = :(begin v = copy(x); u = copy(x); w = v; if x[1] > 0; w = r10_same(v, r10_nine!(u)); end; w[1] = 9.0; v[1] + u[1] end),
    direct = :(begin v = copy(x); u = copy(x); w = view(v, r10_nine!(u) > 0 ? (1:2) : (2:3)); w[1] = 9.0; v[1] + u[1] end),
    ident = :(begin v = copy(x); u = copy(x); w = identity(v); w[1] = r10_nine!(u); v[1] + u[1] end),
    record = :(begin v = copy(x); u = copy(x); o = (; v, t = r10_nine!(u)); v[1] = 9.0; o.v[1] + u[1] + o.t end),
    record2 = :(begin v = copy(x); u = copy(x); o = (; v, t = r10_nine!(u)); w = o.v; w[1] = 9.0; v[1] + u[1] + o.t end),
    rows = :(begin v = copy(x); u = copy(x); rows = [v, r10_nine!(u) .* x]; rows[1][1] = 9.0; v[1] + u[1] end),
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

runall(bodies, (:H, :P, :D), :r10b)
end

error("compare the verdicts with main")
