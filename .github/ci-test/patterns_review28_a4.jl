module R8A4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8d_walk(adj, x) = begin s = 0.0; for i in eachindex(adj); for (j, w) in adj[i]; s += w * x[j]; end; end; s end
@traceable r8d_degree(adj) = begin d = zeros(Int, length(adj)); for (i, a) in enumerate(adj); d[i] = length(a); end; d end
@traceable r8d_near(adj, i, x) = sum(x[j] for j in adj[i]; init = 0.0)
@traceable r8d_flat(rows) = reduce(vcat, rows)
@traceable r8d_size(rows) = begin n = 0; for r in rows; n += length(r); end; n end
@traceable r8d_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8d_edges(adj) = begin out = Tuple{Int,Int}[]; for i in eachindex(adj), j in adj[i]; push!(out, (i, j)); end; out end
@traceable r8d_field(adj, x) = begin s = 0.0; for a in adj, e in a; s += e.w * x[e.j]; end; s end
@traceable r8d_first(rows, k) = rows[k][1]
@traceable r8d_call(f, a) = f(a) + f(a)
bodies = (
    # weighted neighbours: lists of tuples in a list that grew
    graph = :(begin adj = Vector{Tuple{Int,Float64}}[]; push!(adj, [(2, 1.5), (3, 2.5)]); push!(adj, [(1, 0.5)]); r8d_walk(adj, x) end),
    graph_even = :(begin adj = Vector{Tuple{Int,Float64}}[]; push!(adj, [(2, 1.5)]); push!(adj, [(1, 0.5)]); r8d_walk(adj, x) end),
    graph_closure = :(begin adj = Vector{Tuple{Int,Float64}}[]; push!(adj, [(2, 1.5), (3, 2.5)]); push!(adj, [(1, 0.5)]); f = i -> sum(w * x[j] for (j, w) in adj[i]); f(1) + 10f(2) end),
    graph_built = :(begin adj = Vector{Tuple{Int,Float64}}[]; for i in 1:3; r = Tuple{Int,Float64}[]; for j in i+1:4; push!(r, (j, x[i])); end; push!(adj, r); end; r8d_walk(adj, x) end),
    graph_int = :(begin adj = Vector{Int}[]; for i in 1:4; r = Int[]; for j in 1:i-1; push!(r, j); end; push!(adj, r); end; sum(r8d_near(adj, i, x) * i for i in 1:4) end),
    graph_deg = :(begin adj = Vector{Int}[]; push!(adj, [2, 3]); push!(adj, Int[]); push!(adj, [1]); d = r8d_degree(adj); d[1] + 10d[2] + 100d[3] + x[1] end),
    graph_flat = :(begin adj = Vector{Int}[]; push!(adj, [2, 3]); push!(adj, Int[]); push!(adj, [1]); i = r8d_flat(adj); sum(x[i]) + x[i[1]] end),
    graph_flat2 = :(begin adj = Vector{Int}[]; for i in 1:3; r = Int[]; i > 1 && push!(r, i); push!(adj, r); end; i = r8d_flat(adj); x[i[1]] + 10x[i[2]] end),
    graph_flat3 = :(begin adj = Vector{Int}[]; for i in 1:3; r = Int[]; i > 1 && push!(r, i); push!(adj, r); end; i = reduce(vcat, adj); x[i[1]] + 10x[i[2]] end),
    graph_flat4 = :(begin adj = Vector{Int}[]; for i in 1:3; r = Int[]; i > 1 && push!(r, i); push!(adj, r); end; f = () -> reduce(vcat, adj); i = f(); x[i[1]] + 10x[i[2]] end),
    graph_edges = :(begin adj = Vector{Int}[]; push!(adj, [2, 3]); push!(adj, [1]); e = r8d_edges(adj); s = 0.0; for (i, j) in e; s += i * x[j]; end; s end),
    graph_rec = :(begin adj = Vector{@NamedTuple{j::Int, w::Float64}}[]; push!(adj, [(; j = 2, w = 1.5), (; j = 3, w = 2.5)]); push!(adj, [(; j = 1, w = 0.5)]); r8d_field(adj, x) end),
    graph_literal = :(begin adj = [[(2, 1.5), (3, 2.5)], [(1, 0.5)]]; r8d_walk(adj, x) end),
    graph_div = :(begin adj = Vector{Tuple{Int,Int}}[]; push!(adj, [(7, 2), (9, 2)]); push!(adj, [(5, 3)]); f = i -> sum(div(a, b) for (a, b) in adj[i]); f(1) + 10f(2) + x[1] end),
    rows_int = :(begin rows = Vector{Int}[]; push!(rows, [7, 9]); push!(rows, [5, 4]); f = k -> rows[k][1] ÷ 2; f(1) + 10f(2) + x[1] end),
    rows_index = :(begin rows = Vector{Int}[]; push!(rows, [2, 1]); push!(rows, [4, 3]); f = k -> sum(x[rows[k]]); f(1) + 10f(2) + x[rows[1][1]] end),
    rows_mats = :(begin rows = Matrix{Float64}[]; for i in 1:3; push!(rows, [x[i] i; 0.0 1.0]); end; f = k -> rows[k][1, 2]; f(2) + sum(rows[3]) + f(1) end),
    rows_mats2 = :(begin rows = Matrix{Float64}[]; for i in 1:3; push!(rows, ones(i, 2)); end; r8d_size(rows) + x[1] end),
    rows_empty = :(begin rows = Vector{Float64}[]; f = () -> length(rows); n = f(); push!(rows, 2 .* x); n + f() + r8d_size(rows) end),
    rows_bools = :(begin rows = Vector{Bool}[]; for i in 1:2; push!(rows, x .> i - 1); end; f = k -> count(rows[k]); f(1) + 10f(2) end),
    rows_nested = :(begin g = Vector{Vector{Float64}}[]; push!(g, [2 .* x, x[1:2]]); push!(g, [3 .* x]); r8d_size(g) + 10g[1][2][1] + sum(r8d_first(g, 2)) end),
    rows_tuple = :(begin rows = Tuple{Vector{Float64},Int}[]; for i in 1:3; push!(rows, (x[1:i], i)); end; f = k -> sum(rows[k][1]) * rows[k][2]; f(2) + 10f(3) end),
    rows_strings = :(begin names = Vector{String}[]; push!(names, ["a", "bc"]); push!(names, ["a"]); f = (k, s) -> count(==(s), names[k]); f(1, "a") + 10f(2, "bc") + x[1] end),
    rows_symbols = :(begin tags = Symbol[]; push!(tags, :a); push!(tags, :b); f = s -> s in tags; (f(:a) ? 1.0 : 2.0) + (f(:c) ? 10.0 : 20.0) + x[1] end),
    path_list = :(begin path = Int[]; push!(path, 2); push!(path, 4); f = k -> x[path[k]]; f(1) + 10f(2) + sum(x[path]) end),
    # functions of what grew
    grown_fn = :(begin v = Float64[]; f = q -> q * length(v) + sum(v); for q in x; push!(v, f(q)); end; sum(v) end),
    grown_twice = :(begin v = Float64[]; f = q -> sum(v) + q; push!(v, 1.0); a = r8d_call(f, 2.0); push!(v, x[2]); a + r8d_call(f, 3.0) end),
    grown_map = :(begin v = Float64[]; for q in x; push!(v, q); end; f = i -> v[i] * 2; sum(map(f, 1:4)) + sum(map(i -> v[i], 1:2)) end),
    grown_do = :(begin v = Float64[]; for q in x; push!(v, q); end; w = map(1:3) do i; v[i] + v[i+1]; end; sum(w) end),
    grown_sum = :(begin v = Float64[]; for q in x; push!(v, q); end; sum(i -> v[i]^2, eachindex(v)) end),
    grown_sorted = :(begin v = Float64[]; for q in x; push!(v, q); end; p = sortperm(v); q = sort(1:4; by = i -> v[i]); p[1] + 10q[1] + 100findfirst(a -> a > 1, v) end),
    grown_rebound = :(begin v = Float64[]; push!(v, 1.0); f = t -> sum(v) * t; v = 2 .* x; f(1.0) + v[1] end),
    # a captured array written through a helper, by calls in several places
    counter = :(begin c = [0.0, 1.0]; tick() = begin c[1] += 1; c[1] end; a = tick() + 10tick(); a + c[1] end),
    writer_loop = :(begin v = copy(x); f = t -> r8d_nine!(v) + t; s = 0.0; for i in 1:3; s += f(i); v[2] += 1; end; s + v[1] end),
    writer_if = :(begin v = copy(x); f = t -> r8d_nine!(v) + t; s = 0.0; if x[1] > 0; s = f(1.0); end; s + v[1] end),
    writer_named = :(begin v = copy(x); f(t) = r8d_nine!(v) + t; s = v[1] + f(1.0) + v[1]; s end),
    writer_after = :(begin v = copy(x); f = t -> r8d_nine!(v) + t; v[2] = 5.0; f(2.0) + v[1] end),
    reader_after = :(begin v = copy(x); f = t -> v[2] + t; v[2] = 5.0; f(2.0) + v[1] end),
    writer_two = :(begin v, w = copy(x), 2 .* x; f = t -> r8d_nine!(v) + r8d_nine!(w) * t; f(2.0) + v[1] + 10w[1] end),
    writer_rows = :(begin rows = [copy(x), 2 .* x]; f = t -> r8d_nine!(rows[1]) + t; f(2.0) + rows[1][1] end),
    writer_nested = :(begin v = copy(x); f = t -> r8d_nine!(v) + t; g = t -> f(t) * 2; g(1.0) + v[1] end),
    writer_nested2 = :(begin v = copy(x); f(t) = r8d_nine!(v) + t; g(t) = f(t) * 2; g(1.0) + v[1] end),
    writer_param = :(begin v = copy(x); f = (v, t) -> r8d_nine!(v) + t; u = 2 .* x; f(u, 2.0) + v[1] + 10u[1] end),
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

runall(bodies, (:H, :P, :D), :r8d)
end

error("compare the verdicts with main")
