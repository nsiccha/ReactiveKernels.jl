module R6G1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable g1_nine(a) = begin a[1] = 9.0; a[2] end
@traceable g1_corner(A) = begin A[1, 1] = 9.0; A[2, 1] end
@traceable g1_exch!(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable g1_exch_sum!(r) = sum([g1_exch!(r), 1.0])
@traceable g1_reset!(; r, q) = begin r[1] = q; 7.0 end
@traceable g1_apply(h, r) = begin r[1][2] += h(r); r[1][2] end
@traceable g1_fill!(r) = begin r[1] .= 4.0; 7.0 end
@traceable g1_second!(r) = begin i = 2; r[i] = 5 .* r[2]; 7.0 end
@traceable g1_first!(r) = begin i = 1; r[i] = 5 .* r[2]; 7.0 end
@traceable g1_alias!(r) = begin q = r; q[1] = 5 .* r[2]; 7.0 end
@traceable g1_local!(r) = begin put(k) = (r[k] = 5 .* r[2]; 7.0); put(1) end
@traceable g1_rec!(r, k) = k == 0 ? 7.0 : begin r[2][1] = 9.0; g1_rec!(r, k - 1) end
@traceable g1_unseen(h, x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += h(1.0); rows[1][2] + 10rows[2][2] end
@traceable g1_grow(h, x) = begin v = copy(x); f = t -> maximum(v .* h(t)); for i in 1:2; push!(v, f(i)); end; w = copy(x); push!(w, (w = 2 .* w; h(sum(w)))); sum(v) + sum(w) + length(v) end
bodies = (
    push_renamed = :(begin v = copy(x); push!(v, (v = [1.0]; 2.0)); sum(v) + 10length(v) end),
    push_natural = :(begin v = copy(x); push!(v, (v = 2 .* v; sum(v))); length(v) + sum(v) end),
    push_kept = :(begin v = copy(x); w = v; push!(v, (v = 2 .* v; sum(v))); length(w) + sum(v) end),
    append_renamed = :(begin w = Float64[]; append!(w, (w = [1.0, 2.0]; w)); sum(w) + 10length(w) end),
    grown = :(g1_grow(t -> 2t, x)),
    closure_plus = :(begin v = copy(x); f = () -> v + v; append!(v, f()); sum(v) + length(v) end),
    closure_dist = :(begin v = copy(x); m = q -> maximum(abs.(v .- q)); push!(v, m(1.0)); push!(v, m(2.0)); sum(v) end),
    closure_index = :(begin v = copy(x); f = k -> v[end] * k + length(v); push!(v, f(2)); push!(v, f(2)); sum(v) end),
    closure_writes = :(begin v = copy(x); w = 2 .* x; f = t -> begin w[1] = t; maximum(v .* t) end; push!(v, f(2)); sum(v) + w[1] end),
    closure_two = :(begin v = copy(x); f = t -> v .* t; g = t -> sum(f(t)); push!(v, g(2)); push!(v, g(1)); sum(v) end),
    rows_eachrow = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(sum(r) for r in eachrow(A); init = g1_corner(A)) end),
    rows_eachcol = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(sum(r) for r in eachcol(A); init = g1_corner(A)) end),
    rows_zip = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(p * sum(r) for (p, r) in zip(x, eachrow(A)); init = g1_corner(A)) end),
    rows_enum = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(i * sum(r) for (i, r) in enumerate(eachrow(A)); init = g1_corner(A)) end),
    rows_named = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; R = eachrow(A); A[1, 1] = 9.0; sum(sum(r) for r in R) end),
    rows_named_before = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; A[1, 1] = 9.0; R = eachrow(A); sum(sum(r) for r in R) end),
    rows_named_after = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; R = eachcol(A); s = sum(sum(r) for r in R); A[1, 1] = 9.0; s + A[1, 1] end),
    rows_loop = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for r in eachcol(A); s += sum(r); end; A[1, 1] = 9.0; s + A[1, 1] end),
    rows_slice = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(sum(r) for r in eachrow(A[1:2, :]); init = g1_corner(A)) end),
    rows_renamed = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(sum(r) for r in eachrow(A); init = (A = 2 .* A; A[1, 1])) + A[1, 1] end),
    src_vec = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(q for q in vec(A); init = g1_corner(A)) end),
    src_flip = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(q for q in A'; init = g1_corner(A)) end),
    src_cond = :(begin v = 2 .* x; sum(q for q in (x[1] > 0 ? v : x); init = g1_nine(v)) end),
    src_cond_moves = :(begin v = 2 .* x; w = 3 .* x; sum(q for q in (v[1] > 5 ? v : w); init = g1_nine(v)) end),
    src_tuple = :(begin v = 2 .* x; sum(sum(q) for q in (v, x); init = g1_nine(v)) end),
    src_tuple_copy = :(begin v = 2 .* x; sum(sum(q) for q in (v[1:2], x, v); init = g1_nine(v)) end),
    src_vect = :(begin v = 2 .* x; sum(sum(q) for q in [v, x]; init = g1_nine(v)) end),
    src_vect_numbers = :(begin v = 2 .* x; sum(q for q in [v[1], v[2], 3.0]; init = g1_nine(v)) end),
    src_view = :(begin v = 2 .* x; sum(q for q in view(v, 1:3); init = g1_nine(v)) end),
    src_view_index = :(begin v = 2 .* x; k = [1, 2, 3]; sum(q for q in view(v, 1:k[2]); init = (k[2] = 3; g1_nine(v))) end),
    len_own = :(begin v = 2 .* x; v[1:length(v)] .= g1_nine(v); sum(v .* (1:4)) end),
    len_other = :(begin v, w = 2 .* x, 3 .* x; v[1:length(w)] .= g1_nine(w); sum(v .* (1:4)) + w[1] end),
    len_size = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; A[1:size(A, 1), 2] .= g1_corner(A); A[1, 2] + 10A[1, 1] end),
    len_div = :(begin v = 2 .* x; v[1:div(length(v), 2)] .= g1_nine(v); sum(v .* (1:4)) end),
    r_second = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_second!(rows); rows[1][2] + 10rows[2][2] end),
    r_first = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_first!(rows); rows[1][2] + 10rows[2][2] end),
    r_alias = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_alias!(rows); rows[1][2] + 10rows[2][2] end),
    r_local = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_local!(rows); rows[1][2] + 10rows[2][2] end),
    r_rec = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_rec!(rows, 2); rows[1][2] + 10rows[2][1] end),
    r_fill = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_fill!(rows); rows[1][2] + 10rows[1][1] end),
    r_index = :(begin rows = [2 .* x, 3 .* x]; i = 2; rows[1][2] += (begin rows[i] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    r_index_end = :(begin rows = [2 .* x, 3 .* x]; i = 2; rows[1][end] = (begin rows[i] = 5 .* x; 7.0 end); rows[1][4] + 10rows[2][2] end),
    r_index_same = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[1][2] += (begin rows[i] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    r_captured = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1] = 5 .* x; 7.0 end; rows[1][2] += sw(); rows[1][2] end),
    r_captured_end = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1] = 5 .* x; 7.0 end; rows[1][end] = sw(); rows[1][4] end),
    r_captured_other = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[2] = 5 .* x; 7.0 end; rows[1][2] += sw(); rows[1][2] + 10rows[2][2] end),
    r_through_sum = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_exch_sum!(rows); rows[1][2] + 10rows[2][2] end),
    r_keyword = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += g1_reset!(; r = rows, q = 5 .* x); rows[1][2] + 10rows[2][2] end),
    r_given = :(begin rows = [2 .* x, 3 .* x]; g1_apply(g1_exch!, rows) end),
    r_unseen = :(g1_unseen(t -> 2t, x)),
    r_pushed = :(begin rows = [2 .* x]; push!(rows, 3 .* x); other = rows; rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    r_dict = :(begin d = Dict(1 => 2 .* x, 2 => 3 .* x); f() = begin d[1] = 5 .* x; 7.0 end; d[1][2] += f(); d[1][2] end),
    r_dotted = :(begin rows = [2 .* x, 3 .* x]; rows[1][2:3] .= (begin rows[1] = 5 .* x; 7.0 end); rows[1][2] end),
    r_row_dotted = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (begin rows[1] = 5 .* x; 7.0 end); rows[1][2] end),
    r_row_plus = :(begin rows = [2 .* x, 3 .* x]; rows[1] .+= (begin rows[2] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    r_whole = :(begin rows = [2 .* x, 3 .* x]; old = rows; rows[1][2] += (begin rows = [x, x]; 7.0 end); rows[1][2] + 10old[1][2] end),
    t_dot = :(begin v = 2 .* x; v[2:3] .= (begin v = 5 .* x; 7.0 end); v[2] end),
    t_dot_plus = :(begin v = 2 .* x; v[2:3] .+= (begin v = 5 .* x; 7.0 end); v[2] end),
    t_whole = :(begin v = 2 .* x; v .= (begin v = 5 .* x; 7.0 end); v[2] end),
    t_whole_plus = :(begin v = 2 .* x; w = v; v .+= (begin v = 5 .* x; 7.0 end); v[2] + 10w[2] end),
    t_plain = :(begin v = 2 .* x; v[2] = (begin v = 5 .* x; 7.0 end); v[2] + v[1] end),
    n_init = :(begin v = 2 .* x; n = 2.0; sum(n * q for q in v; init = (n = 3.0; 1.0)) + n end),
    l_base = :(log(2.0, x[4]) + log(x[4], 3.0) + log(2, x[4])),
    l_base_dot = :(sum(log.(2.0, x .+ 1)) + sum(log.(x .+ 1.5, 3.0))),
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

runall(bodies, (:H, :P, :D), :g1)
end

error("compare the verdicts with main")
