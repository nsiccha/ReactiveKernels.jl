module R15A
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r15_mat(x) = [x[i] + 10j for i in 1:4, j in 1:2]
@traceable r15_z!(a) = begin a[4] = 0.0; nothing end
@traceable r15_more!(a) = begin push!(a, 1.0); nothing end
@traceable r15_deep!(r) = begin r[2][1] = 9.0; nothing end
@traceable r15_loop!(a) = begin s = 0.0; for q in a; s += q; r15_z!(a); end; s end
bodies = (;
    live = :(begin A = r15_mat(x); s = 0.0; for q in A; s += q; A[4, 2] = 0.0; end; s end),
    live_vec = :(begin A = r15_mat(x); s = 0.0; for q in vec(A); s += q; A[4, 2] = 0.0; end; s end),
    live_vec_named = :(begin A = r15_mat(x); v = vec(A); s = 0.0; for q in v; s += q; A[4, 2] = 0.0; end; s end),
    live_vec_wide = :(begin A = r15_mat(x)[1:2, :]; s = 0.0; for q in vec(A); s = 3s + q; A[2, 2] = 0.0; end; s end),
    live_col = :(begin A = r15_mat(x); s = 0.0; for q in view(A, :, 2); s += q; A[4, 2] = 0.0; end; s end),
    live_flip = :(begin A = r15_mat(x); s = 0.0; for q in A'; s = 2s + q; A[4, 2] = 0.0; end; s end),
    live_enum = :(begin A = r15_mat(x); s = 0.0; for (i, q) in enumerate(A); s += i * q; A[4, 2] = 0.0; end; s end),
    live_two = :(begin A = r15_mat(x); s = 0.0; for (p, q) in zip(A, vec(A)); s += p * q; A[4, 2] = 0.0; end; s end),
    live_rec = :(begin r = (; A = r15_mat(x)); s = 0.0; for q in r.A; s += q; r.A[4, 2] = 0.0; end; s end),
    live_row = :(begin rows = [r15_mat(x), 2 .* r15_mat(x)]; s = 0.0; for q in rows[1]; s += q; rows[1][4, 2] = 0.0; end; s end),
    live_other = :(begin A = r15_mat(x); B = A; s = 0.0; for q in B; s += q; A[4, 2] = 0.0; end; s end),
    live_f = :(begin A = r15_mat(x); s = 0.0; z!(a) = (a[4, 2] = 0.0); for q in A; s += q; z!(A); end; s end),
    dead = :(begin A = r15_mat(x); s = 0.0; for q in copy(A); s += q; A[4, 2] = 0.0; end; s end),
    sum_live = :(begin A = r15_mat(x); sum(begin A[4, 2] = 0.0; q end for q in A) end),
    v_live = :(begin v = copy(x); s = 0.0; for q in v; s += q; v[4] = 0.0; end; s end),
    f_vector = :(begin v = 2 .* x; s = 0.0; z!(a) = (a[4] = 0.0); for q in v; s += q; z!(v); end; s + v[4] end),
    f_input = :(begin s = 0.0; v = x; z!(a) = (a[4] = 0.0); for q in v; s += q; w = copy(v); z!(w); end; s + v[4] end),
    f_named = :(begin v = 2 .* x; w = v; s = 0.0; z!(a) = (a[4] = 0.0); for q in w; s += q; z!(v); end; s + v[4] end),
    f_enum = :(begin v = 2 .* x; s = 0.0; for (i, q) in enumerate(v); s += i * q; r15_z!(v); end; s + v[4] end),
    f_zip = :(begin v = 2 .* x; s = 0.0; for (p, q) in zip(x, v); s += p * q; r15_z!(v); end; s + v[4] end),
    f_nested = :(begin v = 2 .* x; w = 3 .* x; s = 0.0; for q in v; for p in w; s += p * q; r15_z!(w); end; r15_z!(v); end; s + v[4] + w[4] end),
    f_nested_one = :(begin v = 2 .* x; s = 0.0; for q in v; for p in v; s += p * q; r15_z!(v); end; end; s + v[4] end),
    f_if = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; if q > 1; r15_z!(v); end; end; s + v[4] end),
    f_grow = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; length(v) < 6 && r15_more!(v); end; s + length(v) end),
    f_rows = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s += sum(r); r15_deep!(rows); end; s + rows[2][1] end),
    f_rows_made = :(begin rows = [k .* x for k in 1:3]; s = 0.0; for r in rows; s += sum(r); r15_deep!(rows); end; s + rows[2][1] end),
    f_keep = :(begin v = 2 .* x; old = v; s = 0.0; for q in v; s += q; r15_z!(v); end; s + old[4] end),
    f_index = :(begin v = 2 .* x; s = 0.0; for i in eachindex(v); s += v[i]; r15_z!(v); end; s + v[4] end),
    f_param = :(begin v = 2 .* x; r15_loop!(v) + v[4] end),
    f_replaced = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; v = 3 .* v; r15_z!(v); end; s + v[1] end),
    f_replaced_after = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; r15_z!(v); v = 3 .* v; end; s + v[1] end),
    f_replaced_if = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; if q > 2; v = 3 .* v; end; r15_z!(v); end; s + v[1] end),
    f_replaced_two = :(begin v = 2 .* x; s = 0.0; for q in v, p in 1:2; s += q * p; r15_z!(v); v = v .+ 1; end; s + v[1] end),
    live_three = :(begin A = r15_mat(x); s = 0.0; for (i, q) in enumerate(vec(A)); s += i * q; A[4, 2] = 0.0; end; s end),
    rebound = :(begin A = r15_mat(x); s = 0.0; for q in A; s += q; A = 2 .* A; A[4, 2] = 0.0; end; s + A[1, 1] end),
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

runall(bodies, (:H, :P, :D), :r15a)
end

error("compare the verdicts with main")
