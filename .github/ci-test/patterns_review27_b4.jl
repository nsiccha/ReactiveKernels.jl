module R7B4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.1, 1.3, -0.25, 2.7]
@traceable r7j_put!(a, q) = begin a[1] = q; a[2] end
@traceable r7j_reader(rows, t) = sum(rows[1] .* t)
bodies = (
    rows32 = :(begin rows = [copy(x), 3 .* x]; f = t -> sum(rows[1] .* t); push!(rows, 4 .* x); f(1.1f0) end),
    rows32b = :(begin rows = [copy(x), 3 .* x]; f = t -> rows[1][1] * rows[1][2] * t; push!(rows, 4 .* x); f(1.1f0) end),
    rows32c = :(begin rows = [copy(x), 3 .* x]; f = t -> r7j_reader(rows, t); push!(rows, 4 .* x); f(1.1f0) end),
    rows32d = :(begin rows = [copy(x), 3 .* x]; f = t -> sum(sum(r .* t) for r in rows); push!(rows, 4 .* x); f(1.1f0) end),
    rows32none = :(begin rows = [copy(x), 3 .* x]; f = t -> sum(rows[1] .* t); f(1.1f0) end),
    rows32list = :(begin rows = V[]; for i in 1:3; push!(rows, i .* x); end; f = t -> sum(rows[1] .* t); f(1.1f0) end),
    rows32empty = :(begin rows = V[]; f = t -> sum(rows[1] .* t); for i in 1:3; push!(rows, i .* x); end; f(1.1f0) end),
    rowsint = :(begin rows = [[1, 2], [3, 4]]; f = () -> rows[1][2] / 2 + rows[2][1] ÷ 2; push!(rows, [5, 6]); f() + 0f0 end),
    rowsint2 = :(begin rows = [[typemax(Int), 2], [3, 4]]; f = () -> rows[1][1] + rows[1][2]; push!(rows, [5, 6]); f() * 1.0 end),
    ints = :(begin v = [typemax(Int), 2]; f = () -> v[1] + v[2]; push!(v, 5); f() * 1.0 end),
    rows_named = :(begin rows = [copy(x), 3 .* x]; f(t) = sum(rows[1] .* t); push!(rows, 4 .* x); f(1.1f0) end),
    rows_named_exp = :(begin rows = [copy(x), 3 .* x]; f(t) = sum(exp.(rows[1] .* t)); push!(rows, 4 .* x); f(1.1f0) end),
    push_loop = :(begin v = copy(x); for i in 1:3; push!(v, (v = copy(v); 1f0 * i)); end; length(v) + sum(v) end),
    push_loop2 = :(begin v = copy(x); u = v; push!(v, (v = [1f0]; 2f0)); push!(v, 3f0); length(v) + 10length(u) + 0f0 end),
    push_let = :(begin v = copy(x); let v = v; push!(v, 1f0); end; length(v) + 0f0 end),
    push_named = :(begin v = copy(x); add!(q) = push!(v, q); add!((v = [1f0]; 2f0)); length(v) + 0f0 end),
    set_renamed = :(begin v = copy(x); u = v; r7j_put!(v, (v = 5 .* x; 2f0)); u[1] + 10v[1] end),
    set_renamed2 = :(begin v = copy(x); a = r7j_put!(v, (v = 5 .* x; 2f0)); a + 10v[1] end),
    pop_renamed = :(begin v = copy(x); insert!(v, 1, (v = [7f0]; 2f0)); v[1] + length(v) end),
    app_renamed = :(begin v = copy(x); w = copy(x); append!(v, (w = v; w)); length(v) + length(w) + 0f0 end),
    app_self = :(begin v = copy(x); append!(v, v); length(v) + sum(v) end),
    dot_two = :(begin v = copy(x); w = copy(x); v .= (w .= 2 .* w; w[1]); v[2] + w[2] end),
    dot_chain = :(begin v = copy(x); w = copy(x); v .= w .= 3f0; v[2] + w[2] end),
    dot_self = :(begin v = copy(x); v .= v .* sum(v) .+ (v[1] = 5f0; 1f0); v[1] + v[2] end),
    dot_view = :(begin v = copy(x); w = view(v, 1:2); w .= (w = [1f0, 2f0]; 9f0); v[1] + w[1] end),
    dot_func = :(begin v = copy(x); h = q -> (v = q; 1f0); v .= 2f0; v[1] end),
    everyday1 = :(begin n = length(x); w = zeros(Float32, n); for i in 1:n; w[i] = sum(x[j] for j in 1:i); end; w ./= sum(w); sum(w .* w) end),
    everyday2 = :(begin acc = Float32[]; keep = q -> q > 0; for q in x; keep(q) && push!(acc, q); end; m = maximum(acc); sum(acc ./ m) end),
    everyday3 = :(begin groups = [Float32[] for _ in 1:2]; for (i, q) in enumerate(x); push!(groups[isodd(i) ? 1 : 2], q); end; sum(sum(g) * k for (k, g) in enumerate(groups)) end),
    everyday4 = :(begin breaks = [1, 3]; sizes = Int[]; bounds = k -> (breaks[k], k < length(breaks) ? breaks[k+1] - 1 : length(x)); for k in 1:2; a, b = bounds(k); push!(sizes, b - a + 1); end; sum(sizes) * x[1] end),
    everyday5 = :(begin out = Float32[]; emit(q) = push!(out, 2q); for q in x; emit(q); end; score = () -> sum(out); score() end),
    everyday6 = :(begin w = copy(x); norm1 = () -> sum(abs.(w)); w ./= norm1(); norm1() end),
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

runall(bodies, (:H, :P, :D), :r7j)
end

error("compare the verdicts with main")
