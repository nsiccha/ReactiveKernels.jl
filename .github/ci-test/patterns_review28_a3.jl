module R8A3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8c_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8c_grow!(a, q) = begin push!(a, q); length(a) end
# replaced on some paths, then written
@traceable r8c_some!(v, c) = begin if c > 0; v = 2 .* v; end; v[1] = 9.0; sum(v) end
@traceable r8c_some_then_helper!(v, c) = begin if c > 0; v = 2 .* v; end; v[2] + r8c_nine!(v) end
@traceable r8c_some_operand!(v, c) = begin if c > 0; v = 2 .* v; end; s = v[1] + r8c_nine!(v) + v[1]; s end
@traceable r8c_loop!(v, n) = begin for i in 1:n; v[i] = 7.0; v = v .+ 1; end; sum(v) end
@traceable r8c_loop_ret!(v, n) = begin for i in 1:n; v[i] = 7.0; v = v .+ 1; end; v end
@traceable r8c_some_ret!(v, c) = begin if c > 0; v = 2 .* v; end; v[1] = 9.0; v end
@traceable r8c_some_pair!(v, c) = begin if c > 0; v = 2 .* v; end; v[1] = 9.0; v, sum(v) end
@traceable r8c_some_rec!(v, c) = begin if c > 0; v = 2 .* v; end; v[1] = 9.0; (; v, n = length(v)) end
@traceable r8c_some_grow!(v, c) = begin if c > 0; v = 2 .* v; end; push!(v, 3.0); sum(v) end
@traceable r8c_some_grow_ret!(v, c) = begin if c > 0; v = 2 .* v; end; push!(v, 3.0); v end
@traceable r8c_grow_then_some!(v, c) = begin push!(v, 3.0); if c > 0; v = 2 .* v; end; v[1] = 9.0; sum(v) end
@traceable r8c_outer_some!(v, c) = begin r8c_some!(v, c) + v[1] end
@traceable r8c_outer_ret!(v, c) = begin w = r8c_some_ret!(v, c); w[2] = 5.0; v[2] + w[1] end
@traceable r8c_outer_some_some!(v, c) = begin if c > 1; v = 3 .* v; end; s = v[2] + r8c_some!(v, c - 1); s + v[1] end
@traceable r8c_let!(v, c) = begin let v = c > 0 ? 2 .* v : v; v[1] = 9.0; end; v[1] end
@traceable r8c_rows_some!(rows, c) = begin if c > 0; rows = [2 .* r for r in rows]; end; rows[1][2] += r8c_nine!(rows[1]); sum(rows[1]) end
@traceable r8c_rows_put!(rows, c) = begin if c > 0; rows = [2 .* r for r in rows]; end; rows[1] = [1.0, 2.0]; sum(rows[1]) + sum(rows[2]) end
@traceable r8c_while!(v) = begin n = 0; while sum(v) < 20; v[1] += 1; v = 2 .* v; n += 1; end; v[2] = 0.0; n + sum(v) end
@traceable r8c_vec!(A) = begin A = vec(A); A[1] = 9.0; sum(A) end
@traceable r8c_maybe_sort!(v, c) = begin if c > 0; v = sort(v); end; for i in eachindex(v); v[i] += i; end; v[1] end
@traceable r8c_short!(v, c) = begin c > 0 && (v = copy(v)); v[1] = 9.0; sum(v) end
@traceable r8c_pick(v, w, c) = c > 0 ? v : w
@traceable r8c_tern!(v, w, c) = begin u = c > 0 ? v : w; u[1] = 9.0; sum(u) end
@traceable r8c_early!(v, c) = begin c > 0 && return v; v = 2 .* v; v[1] = 9.0; v end
t(name, args...) = nothing
bodies = (
    some_no = :(begin v = copy(x); a = r8c_some!(v, -1.0); a + 10v[1] end),
    some_yes = :(begin v = copy(x); a = r8c_some!(v, 1.0); a + 10v[1] end),
    some_data = :(begin v = copy(x); a = r8c_some!(v, x[3]); a + 10v[1] end),
    some_sum = :(begin v = copy(x); a = v[1] + r8c_some!(v, x[3]) + v[1]; a + 10v[1] end),
    then_helper = :(begin v = copy(x); a = r8c_some_then_helper!(v, x[3]); a + 10v[1] end),
    operand_no = :(begin v = copy(x); a = r8c_some_operand!(v, x[3]); a + 10v[1] end),
    operand_yes = :(begin v = copy(x); a = r8c_some_operand!(v, x[1]); a + 10v[1] end),
    loop = :(begin v = copy(x); a = r8c_loop!(v, 3); a + 10v[1] + 100v[2] end),
    loop_ret = :(begin v = copy(x); w = r8c_loop_ret!(v, 2); sum(w) + 10v[1] + 100v[2] end),
    loop_zero = :(begin v = copy(x); w = r8c_loop_ret!(v, 0); w[1] = 4.0; v[1] end),
    ret_no = :(begin v = copy(x); w = r8c_some_ret!(v, x[3]); w[2] = 4.0; v[1] + 10v[2] + 100w[1] end),
    ret_yes = :(begin v = copy(x); w = r8c_some_ret!(v, x[1]); w[2] = 4.0; v[1] + 10v[2] + 100w[1] end),
    pair_no = :(begin v = copy(x); w, s = r8c_some_pair!(v, x[3]); w[2] = 4.0; v[1] + 10v[2] + 100w[1] + s end),
    pair_read = :(begin v = copy(x); w, s = r8c_some_pair!(v, x[3]); v[1] + 10v[2] + 100w[1] + s end),
    rec_no = :(begin v = copy(x); r = r8c_some_rec!(v, x[3]); r.v[2] = 4.0; v[1] + 10v[2] + 100r.v[1] + r.n end),
    rec_read = :(begin v = copy(x); r = r8c_some_rec!(v, x[1]); v[1] + 10v[2] + 100r.v[1] + r.n end),
    grow_no = :(begin v = copy(x); a = r8c_some_grow!(v, x[3]); a + 10length(v) end),
    grow_yes = :(begin v = copy(x); a = r8c_some_grow!(v, x[1]); a + 10length(v) end),
    grow_ret = :(begin v = copy(x); w = r8c_some_grow_ret!(v, x[3]); sum(w) + 10length(v) end),
    grow_ret_sum = :(begin v = copy(x); a = length(v) + sum(r8c_some_grow_ret!(v, x[3])) + length(v); a end),
    grow_then = :(begin v = copy(x); a = r8c_grow_then_some!(v, x[1]); a + 10length(v) + v[1] end),
    grow_then_no = :(begin v = copy(x); push!(v, 1.0); a = r8c_grow_then_some!(v, x[3]); a + 10length(v) + v[1] end),
    outer_no = :(begin v = copy(x); a = r8c_outer_some!(v, x[3]); a + 10v[1] end),
    outer_yes = :(begin v = copy(x); a = r8c_outer_some!(v, x[1]); a + 10v[1] end),
    outer_ret = :(begin v = copy(x); a = r8c_outer_ret!(v, x[3]); a + 10v[1] + v[2] end),
    outer_ret2 = :(begin v = copy(x); a = r8c_outer_ret!(v, x[1]); a + 10v[1] + v[2] end),
    some_some = :(begin v = copy(x); a = r8c_outer_some_some!(v, x[4]); a + 10v[1] end),
    some_some2 = :(begin v = copy(x); a = r8c_outer_some_some!(v, x[1]); a + 10v[1] end),
    in_let = :(begin v = copy(x); a = r8c_let!(v, x[3]); a + 10v[1] end),
    in_let2 = :(begin v = copy(x); a = r8c_let!(v, x[1]); a + 10v[1] end),
    rows_some = :(begin rows = [copy(x), 2 .* x]; a = r8c_rows_some!(rows, x[3]); a + 10rows[1][1] + rows[1][2] end),
    rows_some2 = :(begin rows = [copy(x), 2 .* x]; a = r8c_rows_some!(rows, x[1]); a + 10rows[1][1] + rows[1][2] end),
    rows_put = :(begin rows = [copy(x), 2 .* x]; a = r8c_rows_put!(rows, x[3]); a + 10rows[1][1] + length(rows[1]) end),
    rows_put2 = :(begin rows = [copy(x), 2 .* x]; a = r8c_rows_put!(rows, x[1]); a + 10rows[1][1] + length(rows[1]) end),
    whiled = :(begin v = copy(x); a = r8c_while!(v); a + 10v[1] + 100v[2] end),
    vecs = :(begin A = [x[1] x[2]; x[3] x[4]]; a = r8c_vec!(A); a + 10A[1, 1] end),
    maybe_sort = :(begin v = copy(x); a = r8c_maybe_sort!(v, x[1]); a + 10v[1] end),
    maybe_sort2 = :(begin v = copy(x); a = r8c_maybe_sort!(v, x[3]); a + 10v[1] end),
    short = :(begin v = copy(x); a = r8c_short!(v, x[3]); a + 10v[1] end),
    short2 = :(begin v = copy(x); a = r8c_short!(v, x[1]); a + 10v[1] end),
    picked = :(begin v, w = copy(x), 2 .* x; u = r8c_pick(v, w, x[1]); u[1] = 9.0; v[1] + 10w[1] end),
    tern = :(begin v, w = copy(x), 2 .* x; a = r8c_tern!(v, w, x[3]); a + v[1] + 10w[1] end),
    early = :(begin v = copy(x); w = r8c_early!(v, x[1]); w[2] = 3.0; v[1] + 10v[2] + 100w[1] end),
    early2 = :(begin v = copy(x); w = r8c_early!(v, x[3]); w[2] = 3.0; v[1] + 10v[2] + 100w[1] end),
    # a new vector made of one that grew, and grown itself
    push_copy = :(begin v = Float64[]; push!(v, x[1]); w = push!(copy(v), 3.0); sum(w) + 10length(v) end),
    push_scaled = :(begin v = Float64[]; push!(v, x[1]); w = push!(v .* 2, 3.0); sum(w) + 10length(v) end),
    push_scaled2 = :(begin v = Float64[]; push!(v, x[1]); w = push!(2 .* v, 3.0); sum(w) + 10length(v) end),
    push_added = :(begin v = Float64[]; push!(v, x[1]); w = append!(v + v, [3.0]); sum(w) + 10length(v) end),
    push_conv = :(begin v = Int[]; push!(v, 2); w = push!(Float64.(v), 3.5); sum(w) + 10length(v) + x[1] end),
    push_collect = :(begin v = Float64[]; push!(v, x[1]); w = push!(collect(v), 3.0); sum(w) + 10length(v) end),
    push_paths = :(begin paths = [[1.0]]; for i in 1:3; push!(paths, push!(copy(paths[end]), x[i])); end; sum(length, paths) + sum(paths[end]) end),
    push_path = :(begin best = Float64[]; cur = Float64[]; for q in x; push!(cur, q); if sum(cur) > sum(best); best = copy(cur); end; end; length(best) + sum(best) end),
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

runall(bodies, (:H, :P, :D), :r8c)
end

error("compare the verdicts with main")
