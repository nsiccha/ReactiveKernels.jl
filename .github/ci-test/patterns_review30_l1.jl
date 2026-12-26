module R9l1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable l1_bump!(a, i) = begin a[i] += 1.0; nothing end
@traceable l1_zero!(a) = begin a[end] = 0.0; nothing end
@traceable l1_scale!(a, c) = begin for i in eachindex(a); a[i] *= c; end; a end
@traceable l1_fill!(a, c) = begin fill!(a, c); nothing end
@traceable l1_more!(a) = begin push!(a, 1.0); nothing end
@traceable l1_row!(r) = begin r[1][1] = 9.0; nothing end
bodies = (
    # new array in the loop, header reads only the length
    copy_in_loop = :(begin v = 2 .* x; for i in 1:length(v); v = copy(v); v[i] += 1.0; end; sum(v) + v[2] end),
    copy_in_loop_q = :(begin v = 2 .* x; s = 0.0; for q in v; v = copy(v); v[1] += q; s = 2s + v[1]; end; s + sum(v) end),
    copy_each = :(begin v = 2 .* x; for i in eachindex(v); v = copy(v); l1_bump!(v, i); end; sum(v) + v[2] end),
    halve_if = :(begin v = 2 .* x; for i in eachindex(v); if v[i] > 1; v = v ./ 2; end; l1_bump!(v, i); end; sum(v) + 10v[2] end),
    halve_inner = :(begin v = 2 .* x; for i in 1:length(v); for j in 1:2; v = 0.5 .* v; l1_bump!(v, j); end; end; sum(v) + 10v[2] end),
    halve_flat = :(begin v = 2 .* x; for i in 1:length(v); v = 0.5 .* v; l1_bump!(v, i); end; sum(v) + 10v[2] end),
    halve_tern = :(begin v = 2 .* x; for i in 1:length(v); v = i > 2 ? 0.5 .* v : v; l1_bump!(v, i); end; sum(v) + 10v[2] end),
    halve_and = :(begin v = 2 .* x; for i in 1:length(v); i > 2 && (v = 0.5 .* v); l1_bump!(v, i); end; sum(v) + 10v[2] end),
    scale_ret = :(begin v = 2 .* x; for i in 1:length(v); v = l1_scale!(v, 0.5); end; sum(v) + 10v[2] end),
    scale_ret2 = :(begin v = 2 .* x; for q in v; v = l1_scale!(v .+ q, 0.5); end; sum(v) + 10v[2] end),
    two_arrays = :(begin v = 2 .* x; w = 3 .* x; for i in 1:length(v); v, w = w, v; l1_bump!(v, i); end; sum(v) + 10w[2] end),
    swap_new = :(begin v = 2 .* x; w = zeros(4); for i in 1:length(v); w = v .+ 1; v = w; l1_bump!(v, i); end; sum(v) + 10w[2] end),
    enum_new = :(begin v = 2 .* x; for (i, q) in enumerate(v); if q > 1; v = v .+ q; end; l1_bump!(v, i); end; sum(v) + 10v[2] end),
    alias_new = :(begin v = 2 .* x; w = copy(v); for i in eachindex(v); if i > 1; w = v .+ i; end; l1_bump!(w, i); end; sum(v) + 10w[2] end),
    best = :(begin best = 2 .* x; for i in 1:length(best); cand = copy(best); l1_bump!(cand, i); if sum(cand) > 4; best = cand; end; end; sum(best) + 10best[2] end),
    best2 = :(begin best = 2 .* x; for q in best; cand = copy(best); cand[1] = q; l1_bump!(cand, 2); if sum(cand) > 4; best = cand; end; end; sum(best) + 10best[2] end),
    whilel = :(begin v = 2 .* x; i = 1; while i <= length(v); if i > 2; v = 0.5 .* v; end; l1_bump!(v, i); i += 1; end; sum(v) end),
    # the same through list growing
    grow_new = :(begin v = 2 .* x; for i in 1:length(v); if i > 2; v = v[1:2]; end; l1_more!(v); end; sum(v) + 10length(v) end),
    grow_copy = :(begin v = 2 .* x; for i in 1:length(v); v = copy(v); push!(v, i); end; sum(v) + 10length(v) end),
    grow_copy2 = :(begin v = Float64[]; for q in x; push!(v, q); end; for q in v; v = copy(v); push!(v, q); end; sum(v) + 10length(v) end),
    deep_copy = :(begin v = [2 .* x, 3 .* x]; for r in v; v = deepcopy(v); v[1][1] += r[2]; end; v[1][1] end),
    matrix_new = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for j in 1:size(A, 2); A = copy(A); A[1, j] = 5.0; end; sum(A) end),
    matrix_new2 = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for j in axes(A, 2); if j > 1; A = 2 .* A; end; l1_zero!(A); end; sum(A) end),
    # real loops over what is written, through other forms
    al_view = :(begin v = 2 .* x; s = 0.0; for q in view(v, 1:4); s = 2s + q; l1_zero!(v); end; s end),
    al_name = :(begin v = 2 .* x; u = v; s = 0.0; for q in u; s = 2s + q; l1_zero!(v); end; s end),
    al_name2 = :(begin v = 2 .* x; u = v; s = 0.0; for q in v; s = 2s + q; l1_zero!(u); end; s + u[4] end),
    al_field = :(begin v = 2 .* x; r = (a = v, b = 1.0); s = 0.0; for q in r.a; s = 2s + q; l1_zero!(v); end; s end),
    al_field2 = :(begin v = 2 .* x; r = (a = v, b = 1.0); s = 0.0; for q in v; s = 2s + q; l1_zero!(r.a); end; s end),
    al_tuple = :(begin v = 2 .* x; r = (v, 1.0); s = 0.0; for q in r[1]; s = 2s + q; l1_zero!(v); end; s end),
    al_pairs = :(begin v = 2 .* x; s = 0.0; for (i, q) in pairs(v); s = 2s + i * q; l1_zero!(v); end; s end),
    al_zip = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for (p, q) in zip(w, v); s = 2s + p * q; l1_zero!(v); end; s end),
    al_zip_name = :(begin v = 2 .* x; w = 3 .* x; z = zip(w, v); s = 0.0; for (p, q) in z; s = 2s + p * q; l1_zero!(v); end; s end),
    al_enum_name = :(begin v = 2 .* x; z = enumerate(v); s = 0.0; for (p, q) in z; s = 2s + p * q; l1_zero!(v); end; s end),
    al_rev = :(begin v = 2 .* x; s = 0.0; for q in reverse(v); s = 2s + q; v[1] = 7.0; l1_zero!(v); end; s end),
    al_itrev = :(begin v = 2 .* x; s = 0.0; for q in Iterators.reverse(v); s = 2s + q; l1_bump!(v, 1); end; s end),
    al_rows = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; l1_row!(rows); end; s + rows[1][1] end),
    al_rows2 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; for q in r; s = 2s + q; l1_zero!(r); end; end; s + rows[1][4] end),
    al_row = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for q in rows[1]; s = 2s + q; l1_row!(rows); l1_zero!(rows[1]); end; s + rows[1][4] end),
    al_let = :(begin v = 2 .* x; s = 0.0; for q in v; let u = v; s = 2s + q; l1_zero!(u); end; end; s end),
    al_let2 = :(begin v = 2 .* x; s = 0.0; for q in v; let v = v; s = 2s + q; l1_zero!(v); end; end; s + v[4] end),
    al_closure = :(begin v = 2 .* x; s = 0.0; g() = l1_zero!(v); for q in v; s = 2s + q; g(); end; s + v[4] end),
    al_break = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; if s > 1; l1_fill!(v, 3.0); s > 9 && break; end; end; s + v[4] end),
    al_cont = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); i == 1 && continue; s = 2s + q; l1_zero!(v); end; s + v[4] end),
    al_after = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; end; l1_zero!(v); for q in v; s = 2s + q; end; s end),
    al_nested3 = :(begin a = 2 .* x; b = 3 .* x; c = 4 .* x; s = 0.0; for p in a; for q in b; for r in c; s = 0.5s + p + q * r; l1_zero!(c); end; l1_zero!(b); end; l1_zero!(a); end; s + a[4] + b[4] + c[4] end),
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

runall(bodies, (:H, :P), :r9l1)
end

error("compare the verdicts with main")
