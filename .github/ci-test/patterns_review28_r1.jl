module R10A
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r10_bad(q) = q > 100
@traceable r10_note!(a, q) = begin a[1] += 1; q > 100 end
@traceable r10_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r10_maybe(v, c, d) = begin if c > d; v = d .* v; end; v end
@traceable r10_same(v, d) = v
bodies = (;
    copied = :(begin v = Float64[]; push!(v, x[1]); w = push!(copy(v), 3.0); sum(w) + length(v) end),
    doubled = :(begin v = Float64[]; push!(v, x[1]); w = push!(v .* 2, 3.0); u = push!(v ./ 2, 1.0); sum(w) + length(v) + 10sum(u) end),
    summed = :(begin v = Float64[]; push!(v, x[1]); w = append!(v + v, [3.0]); sum(w) + length(v) end),
    collected = :(begin v = Float64[]; push!(v, x[1]); w = push!(collect(v), 3.0); sum(w) + length(v) end),
    itself = :(begin v = Float64[]; push!(v, x[1]); w = append!(copy(v), v); sum(w) + length(v) end),
    best = :(begin best = Float64[]; push!(best, 0.0); for q in x; cand = push!(copy(best), q); sum(cand) > sum(best) && (best = cand); end; sum(best) + length(best) end),
    named = :(begin v = Float64[]; push!(v, x[1]); f = () -> v; push!(f(), 2.0); length(v) + v[1] end),
    named_rows = :(begin v = [2 .* x]; push!(v, x); f = () -> v; push!(f(), 2 .* x); length(v) + v[1][1] end),
    maybe = :(begin v = copy(x); u = copy(x); w = r10_maybe(v, x[3] - 1, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    maybe_new = :(begin v = copy(x); u = copy(x); w = r10_maybe(v, x[1] + 10, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] + 10w[2] end),
    maybe_tuple = :(begin v = copy(x); u = copy(x); w, t = r10_maybe(v, x[3] - 1, r10_nine!(u)), 2.0; w[1] = 9.0; v[1] + u[1] + t end),
    same = :(begin v = copy(x); u = copy(x); w = r10_same(v, r10_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    block = :(begin v = copy(x); w = begin t = 2.0; r10_maybe(v, x[3] - 1, t) end; w[1] = 9.0; v[1] end),
    or14 = foldr((i, r) -> Expr(:||, :(r10_bad(x[1] + $i)), r), 1:14; init = :(r10_bad(x[2]))),
    and14 = foldr((i, r) -> Expr(:&&, :(!r10_bad(x[1] + $i)), r), 1:14; init = :(r10_bad(x[2]))),
    mixed14 = foldr((i, r) -> isodd(i) ? Expr(:||, :(r10_bad(x[1] + $i)), r) : Expr(:&&, :(!r10_bad(x[1] + $i)), r), 1:14; init = :(r10_bad(x[2]))),
    left14 = foldl((l, i) -> Expr(:||, l, :(r10_bad(x[1] + $i))), 1:14; init = :(r10_bad(x[2]))),
    in_if = :(begin s = 1.0; if $(foldr((i, r) -> Expr(:||, :(r10_bad(x[1] + $i)), r), 1:12; init = :(r10_bad(x[2] + 200)))); s = 2.0; end; s end),
    counts = :(begin n = zeros(2); t = $(foldr((i, r) -> Expr(:||, :(r10_note!(n, x[1] + 30 * $i)), r), 1:8; init = :(x[2] > 0))); n[1] + 10 * t end),
    counts_and = :(begin n = zeros(2); t = $(foldr((i, r) -> Expr(:&&, :(!r10_note!(n, x[1] + 30 * $i)), r), 1:8; init = :(x[2] > 0))); n[1] + 10 * t end),
    twice = :(begin n = zeros(2); for i in 1:3; if r10_note!(n, 40.0 * i) || r10_note!(n, 50.0 * i) || i == 2; n[2] += i; end; end; n[1] + 100n[2] end),
    last_and = :(begin s = 0.0; for i in 1:4; x[i] > 0 && r10_bad(100x[i]) && (s += x[i]); end; s end),
    leaves = :(begin s = 0.0; for i in 1:4; (r10_bad(100x[i]) || x[i] < 0) && continue; s += x[i]; end; s end),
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

runall(bodies, (:H, :P, :D), :r10a)
end

error("compare the verdicts with main")
