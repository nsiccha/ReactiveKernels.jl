module R7A4
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r7d_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r7d_corner(A) = begin A[1, 2] = 9.0; A[2, 1] end
@traceable r7d_two(a, b) = a + 10b
const R7A = :(A = [x[1] x[2]; x[3] x[4]] .* 2)
g(src, el = :q) = :(begin v = 2 .* x; w = 3 .* x; sum($el for q in $src; init = r7d_nine(v)) end)
m(src, el = :(sum(q)), i = :(r7d_corner(A))) = :(begin A = [x[1] x[2]; x[3] x[4]] .* 2; sum($el for q in $src; init = $i) end)
bodies = (
    atview = g(:(@view v[1:3])), atview_end = g(:(@view v[1:end-1])), views = :(begin v = 2 .* x; @views sum(q for q in v[1:3]; init = r7d_nine(v)) end),
    itrev = g(:(Iterators.reverse(v))), rev = g(:(reverse(v))), take = g(:(Iterators.take(v, 2))), drop = g(:(Iterators.drop(v, 1))), itfilter = g(:(Iterators.filter(q -> q > 0, v))),
    skipm = g(:(skipmissing(v))), convertv = g(:(convert(Vector{Float64}, v))), floatv = g(:(float(v))), floatdot = g(:(float.(v))), realv = g(:(real(v))), collectv = g(:(collect(v))),
    ternary = g(:(x[1] > 0 ? v : w)), blockv = g(:(begin v end)), firstt = g(:(first((v, w)))), tupidx = g(:((v, w)[1])), record = g(:((; v, w).v)),
    nested_view = g(:(view(view(v, 1:3), 1:2))), view_idx = g(:(view(v, [2, 1, 1]))), view_mask = g(:(view(v, v .> 0))), view_colon = g(:(view(v, :))), reshapev = g(:(reshape(v, 2, 2))), reshapec = g(:(reshape(v, :, 2))),
    vecrow = g(:(vec(reshape(v, 2, 2)))), cols = g(:(eachcol(reshape(v, 2, 2))), :(sum(q))), rows = g(:(eachrow(reshape(v, 2, 2))), :(sum(q) * q[1])), adj = g(:(v')), trans = g(:(transpose(v))), mulgen = g(:(v .* 1.0)),
    enumview = :(begin v = 2 .* x; sum(i * q for (i, q) in enumerate(view(v, 1:3)); init = r7d_nine(v)) end),
    zipviews = :(begin v = 2 .* x; sum(p * q for (p, q) in zip(view(v, 1:3), Iterators.reverse(v)); init = r7d_nine(v)) end),
    ziprows = m(:(zip(eachrow(A), eachcol(A))), :(sum(q[1]) * sum(q[2]))), rowsA = m(:(eachrow(A)), :(q[1] * q[2])), adjA = m(:(eachcol(A')), :(q[1] * q[2])), vecA = m(:(vec(A)), :q), vecAt = m(:(vec(A')), :q), vecP = m(:(vec(permutedims(A))), :q),
    sliceA = m(:(view(A, 1, :)), :q), sliceA2 = m(:(A[1, :]), :q), slices = m(:(eachslice(A; dims = 1)), :(q[1] * q[2])), selectd = m(:(selectdim(A, 1, 1)), :q), plainA = m(:A, :q), diagA = m(:(Symmetric(A)), :q),
    nestedgen = :(begin v = 2 .* x; w = 3 .* x; sum(p * q for p in w for q in v; init = r7d_nine(v)) end),
    nestedgen2 = :(begin v = 2 .* x; w = 3 .* x; sum(p * q for p in v for q in w; init = (w = [1.0, 2.0]; 1.0)) end),
    prodgen = :(begin v = 2 .* x; w = 3 .* x; sum(p * q for p in w, q in v; init = r7d_nine(v)) end),
    prodgen2 = :(begin v = 2 .* x; w = 3 .* x; sum(p * q for p in v, q in w; init = (w = [1.0, 2.0]; 1.0)) end),
    renamed_src = :(begin v = 2 .* x; sum(q for q in view(v, 1:3); init = (v = [7.0, 8.0, 9.0]; 1.0)) end),
    renamed_src2 = :(begin v = 2 .* x; sum(q for q in v; init = (v = [7.0, 8.0, 9.0]; 1.0)) + sum(v) end),
    renamed_n = :(begin n = 1; v = 2 .* x; sum(q for q in v[n:3]; init = (n = 2; 1.0)) + n end),
    renamed_view_n = :(begin n = 1; v = 2 .* x; sum(q for q in view(v, n:3); init = (n = 2; 1.0)) + n end),
    renamed_view_n1 = :(begin n = 1; v = 2 .* x; sum(q for q in view(v, 1:n+1); init = (n = 3; 1.0)) + n end),
    renamed_el = :(begin n = 2.0; sum(n * q for q in x if q < n; init = (n = 1.0; 0.0)) + n end),
    renamed_len = :(begin v = 2 .* x; sum(q * length(v) for q in x; init = (v = [1.0]; 0.0)) end),
    renamed_own = :(begin q = 3.0; sum(2q for q in x; init = (q = 5.0; q)) + q end),
    renamed_type = :(begin n = 2; sum(n * q for q in x; init = (n = 2.5; 0.0)) + n end),
    renamed_plus = :(begin n = 2; sum(n * q for q in x; init = (n += 1; 0.0)) + n end),
    renamed_fn = :(begin h = t -> 2t; sum(h(q) for q in x; init = (h = t -> 3t; 0.0)) end),
    call_two = :(begin v = 2 .* x; r7d_two(sum(q for q in v), r7d_nine(v)) end), call_two_r = :(begin v = 2 .* x; r7d_two(r7d_nine(v), sum(q for q in v)) end),
    maxgen = :(begin v = 2 .* x; maximum(q for q in view(v, 1:3); init = r7d_nine(v)) end), foldgen = :(begin v = 2 .* x; foldl((a, q) -> 0.5a + q, view(v, 1:3); init = r7d_nine(v)) end),
    eager_view = :(begin v = 2 .* x; sum(view(v, 1:3); init = r7d_nine(v)) end), eager_vec = :(begin A = [x[1] x[2]; x[3] x[4]]; sum(vec(A) .* (1:4)) + sum(vec(A); init = r7d_corner(A)) end),
    eager_abs = :(begin A = [x[1] x[2]; x[3] x[4]]; sum(abs, vec(A); init = r7d_corner(A)) end), eager_two = :(begin A = [x[1] x[2]; x[3] x[4]]; dotsum(a, b) = sum(a) * b; dotsum(vec(A), r7d_corner(A)) end),
    named_rows = :(begin A = [x[1] x[2]; x[3] x[4]] .* 2; R = eachrow(A); sum(q[1] * q[2] for q in R; init = r7d_corner(A)) end),
    named_view = :(begin v = 2 .* x; w = view(v, 1:3); sum(q for q in w; init = r7d_nine(v)) end),
    row_src = :(begin rows = [2 .* x, 3 .* x]; sum(q for q in rows[1]; init = r7d_nine(rows[1])) end), field_src = :(begin o = (; v = 2 .* x); sum(q for q in o.v; init = r7d_nine(o.v)) end),
    rows_src = :(begin rows = [2 .* x, 3 .* x]; sum(sum(r) for r in rows; init = r7d_nine(rows[1])) end), rows_put = :(begin rows = [2 .* x, 3 .* x]; sum(sum(r) for r in rows; init = (rows[2] = 5 .* x; 0.0)) end),
    tuple_src = :(begin v = 2 .* x; sum(sum(q) for q in (v, 2 .* v); init = r7d_nine(v)) end), tuple_src2 = :(begin v = 2 .* x; sum(sum(q) for q in (v[1:2], (v)); init = (v = [1.0]; 0.0)) end),
    pairs_src = :(begin v = 2 .* x; sum(i * q for (i, q) in pairs(v); init = r7d_nine(v)) end), dict_src = :(begin d = Dict(1 => 2.0); sum(q for q in values(d); init = (d[1] = 5.0; 1.0)) end),
    eachidx = :(begin v = 2 .* x; sum(v[i] for i in eachindex(v); init = r7d_nine(v)) end), eachidx2 = :(begin v = 2 .* x; sum(v[i] for i in 1:length(v); init = r7d_nine(v)) end),
    anygen = :(begin v = 2 .* x; r7d_two(any(q > 8 for q in v) ? 1.0 : 2.0, r7d_nine(v)) end), compr = :(begin v = 2 .* x; r7d_two(sum([q for q in view(v, 1:3)]), r7d_nine(v)) end),
    loop_rows_store = :(begin A = zeros(2, 2); for (i, r) in enumerate(eachrow(A)); r .= x[i]; end; A[1, 2] + 10A[2, 1] end),
    loop_rows = :(begin A = [x[1] x[2]; x[3] x[4]]; s = 0.0; for r in eachrow(A); s = 2s + sum(r); end; s end),
    rows_collected = :(begin A = [x[1] x[2]; x[3] x[4]]; R = [copy(r) for r in eachrow(A)]; A[1, 1] = 9.0; R[1][1] + A[1, 1] end),
    rows_unused_after = :(begin A = [x[1] x[2]; x[3] x[4]]; R = eachrow(A); s = sum(sum(r) for r in R); A[1, 1] = 9.0; s + sum(A) end),
    rows_mapped = :(begin A = [x[1] x[2]; x[3] x[4]]; n = map(norm, eachrow(A)); A ./= n; A[1, 1] + 10A[2, 2] end),
    rows_sums = :(begin A = [x[1] x[2]; x[3] x[4]]; r = sum.(eachrow(A)); A[1, 1] = 9.0; r[1] + A[1, 1] end),
    rows_first = :(begin A = [x[1] x[2]; x[3] x[4]]; r = first(eachrow(A)); A[1, 1] = 9.0; sum(r) end),
    rows_zip = :(begin A = [x[1] x[2]; x[3] x[4]]; b = zeros(2); for (k, r) in zip(1:2, eachrow(A)); b[k] = r[1] * r[2]; end; A[1, 1] = 9.0; b[1] + A[1, 1] end),
    rows_comp = :(begin A = [x[1] x[2]; x[3] x[4]]; b = [sum(r) for r in eachrow(A)]; A .-= b; sum(A .* A) end),
    rows_view = :(begin A = [x[1] x[2]; x[3] x[4]]; b = [view(r, 1:1) for r in eachrow(A)]; A[1, 1] = 9.0; b[1][1] end),
    loop_matrix_live = :(begin A = [x[1] x[2]; x[3] x[4]]; s = 0.0; for q in A; s += q; A[2, 2] = 0.0; end; s end),
    loop_vec_live = :(begin A = [x[1] x[2]; x[3] x[4]]; s = 0.0; for q in vec(A); s += q; A[2, 2] = 0.0; end; s end),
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

runall(bodies, (:H, :P, :D), :r7d)
end

error("compare the verdicts with main")
