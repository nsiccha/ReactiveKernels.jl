module R8B3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8j_bad(q) = q > 100
@traceable r8j_longer(v, q) = push!(copy(v), q)
chain(n) = foldr((i, r) -> Expr(:||, :(r8j_bad(x[1] + $i)), r), 1:n; init = :(r8j_bad(x[2])))
ands(n) = foldr((i, r) -> Expr(:&&, :(!r8j_bad(x[1] + $i)), r), 1:n; init = :(r8j_bad(x[2])))
function timed(kind, n, cond)
    f, k = Symbol(:r8jt_, kind, n), Symbol(:kr8jt_, kind, n)
    Core.eval(@__MODULE__, :(@traceable $f(x) = begin h0 = Float64[]; push!(h0, 0); s = 1.0; if $cond; s = 2.0; end; s + h0[1] end))
    kk = Core.eval(@__MODULE__, :(@kernel $k(s::Float64, x::V) = begin q = $f(x); total = s * q end))
    t = @elapsed src = try; string(jax_source(kk; have = (:s, :x), want = :total, data = (:x,))); catch e; sprint(showerror, e); end
    println("TIMED ", kind, " ", n, " ", round(t; digits = 2), " s, text ", length(src))
end
for n in (4, 6, 8, 9); timed(:or, n, chain(n)); end
for n in (4, 6, 8, 9); timed(:and, n, ands(n)); end
bodies = (
    path_copy = :(begin path = Int[]; push!(path, 1); next = push!(copy(path), 3); length(path) + 10length(next) + x[next[2]] end),
    path_scaled = :(begin v = Float64[]; for q in x; push!(v, q); end; w = push!(v ./ 2, 1.0); sum(w) + v[1] end),
    path_cumsum = :(begin v = Float64[]; for q in x; push!(v, q); end; w = push!(cumsum(v), 1.0); sum(w) + v[1] end),
    path_sorted = :(begin v = Float64[]; for q in x; push!(v, q); end; w = push!(sort(v), 9.0); sum(w) + w[1] end),
    path_helper = :(begin v = Float64[]; for q in x; push!(v, q); end; w = r8j_longer(v, 9.0); sum(w) + length(v) end),
    path_loop = :(begin best = Float64[]; for q in x; cand = push!(copy(best), q); if sum(cand) > sum(best); best = cand; end; end; sum(best) + length(best) end),
    path_append = :(begin v = Float64[]; for q in x; push!(v, q); end; w = append!(copy(v), v); sum(w) + length(w) end),
    path_two = :(begin v = Float64[]; for q in x; push!(v, q); end; w = copy(v); push!(w, 1.0); sum(w) + length(v) end),
    path_rows = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); more = push!(copy(rows), 3 .* x); length(rows) + 10length(more) + more[2][1] end),
    path_array = :(begin v = 2 .* x; w = push!(copy(v), 1.0); sum(w) + length(v) end),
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

runall(bodies, (:H, :P), :r8j)
end

error("compare the verdicts with main")
