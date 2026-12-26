module R8B2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8i_double(v, c) = c > 0 ? 2 .* v : v
@traceable r8i_double2(v, c) = begin if c > 0; v = 2 .* v; end; v end
@traceable r8i_pos(v) = begin any(v .< 0) || return v; max.(v, 0.0) end
@traceable r8i_as_vec(v) = vec(v)
@traceable r8i_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8i_inner!(v, c) = begin w = r8i_double(v, c); w[1] = 9.0; sum(w) + v[1] end
@traceable r8i_sort_rows!(rows) = begin n = length(rows); for i in 1:n, j in 1:n-i; if rows[j][1] > rows[j+1][1]; rows[j], rows[j+1] = rows[j+1], rows[j]; end; end; nothing end
@traceable r8i_rotate!(rows) = begin t = rows[1]; for i in 1:length(rows)-1; rows[i] = rows[i+1]; end; rows[end] = t; nothing end
@traceable r8i_swapA!(A) = begin A[1, :], A[2, :] = A[2, :], A[1, :]; nothing end
@traceable r8i_tidy(v) = begin v = v .+ 1; push!(v, 2.0); v end
bodies = (
    # rows exchanged after the list was written
    swap_owned = :(begin rows = [2 .* x, 3 .* x]; rows[1] = 5 .* x; rows[1], rows[2] = rows[2], rows[1]; rows[1][2] + 10rows[2][2] end),
    swap_twice = :(begin rows = [2 .* x, 3 .* x]; rows[1], rows[2] = rows[2], rows[1]; rows[1], rows[2] = rows[2], rows[1]; rows[1][2] + 10rows[2][2] end),
    swap_loop = :(begin rows = [2 .* x, 3 .* x, 4 .* x]; for i in 1:2; rows[i], rows[i+1] = rows[i+1], rows[i]; end; rows[1][2] + 10rows[2][2] + 100rows[3][2] end),
    swap_if = :(begin rows = [2 .* x, 3 .* x]; if x[1] > 0; rows[1], rows[2] = rows[2], rows[1]; end; rows[1][2] + 10rows[2][2] end),
    swap_push = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); push!(rows, 3 .* x); rows[1], rows[2] = rows[2], rows[1]; rows[1][2] + 10rows[2][2] end),
    swap_push_fn = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); push!(rows, 3 .* x); r8i_rotate!(rows); rows[1][2] + 10rows[2][2] end),
    sort_rows = :(begin rows = [5 .* x, 3 .* x, 4 .* x]; r8i_sort_rows!(rows); rows[1][2] + 10rows[2][2] + 100rows[3][2] end),
    sort_here = :(begin rows = [5 .* x, 3 .* x, 4 .* x]; for i in 1:3, j in 1:3-i; if rows[j][1] > rows[j+1][1]; rows[j], rows[j+1] = rows[j+1], rows[j]; end; end; rows[1][2] + 10rows[2][2] + 100rows[3][2] end),
    rotate = :(begin rows = [5 .* x, 3 .* x, 4 .* x]; r8i_rotate!(rows); rows[1][2] + 10rows[2][2] + 100rows[3][2] end),
    rotate_here = :(begin rows = [5 .* x, 3 .* x, 4 .* x]; t = rows[1]; for i in 1:2; rows[i] = rows[i+1]; end; rows[3] = t; rows[1][2] + 10rows[2][2] + 100rows[3][2] end),
    temp_here = :(begin rows = [5 .* x, 3 .* x]; t = rows[1]; rows[1] = rows[2]; rows[2] = t; rows[1][2] + 10rows[2][2] end),
    temp_kept = :(begin rows = [5 .* x, 3 .* x]; rows[1] = 2 .* x; t = rows[1]; rows[1] = 7 .* x; t[2] + 10rows[1][2] end),
    temp_loop = :(begin rows = [5 .* x, 3 .* x]; s = 0.0; for i in 1:2; old = rows[1]; rows[1] = 2 .* rows[2]; s += old[2]; end; s end),
    best_row = :(begin rows = [5 .* x, 3 .* x]; best = rows[1]; for i in 1:3; rows[1] = i .* x; if rows[1][2] > best[2]; best = rows[1]; end; end; best[2] end),
    hist_row = :(begin hist = [zeros(4) for _ in 1:3]; for i in 2:3; hist[i] = hist[i-1] .+ x; end; prev = hist[2]; hist[2] = 9 .* x; prev[2] + 10hist[3][2] end),
    swap_matrix = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; A[1, 1] = 4.0; A[1, :], A[2, :] = A[2, :], A[1, :]; sum(A .* [1 2 3; 4 5 6]) end),
    swap_matrix_fn = :(begin A = [x[i] * j for i in 1:2, j in 1:3]; r8i_swapA!(A); A[1, 1] + 10A[2, 1] + 100A[1, 3] end),
    swap_tuple = :(begin st = [(x[1], 2 .* x), (x[2], 3 .* x)]; st[1], st[2] = st[2], st[1]; st[1][1] + 10st[2][2][2] end),
    leap_rows = :(begin a = [zeros(4), copy(x)]; for i in 1:3; a[1], a[2] = a[2], a[1] .+ a[2]; end; a[1][2] + 10a[2][2] end),
    # a helper that may give back its argument
    ret_no = :(begin v = copy(x); w = r8i_double(v, x[3]); w[1] = 9.0; v[1] + 10w[1] + w[2] end),
    ret_yes = :(begin v = copy(x); w = r8i_double(v, x[1]); w[1] = 9.0; v[1] + 10w[1] + w[2] end),
    ret_no2 = :(begin v = copy(x); w = r8i_double2(v, x[3]); w[1] = 9.0; v[1] + 10w[1] + w[2] end),
    ret_yes2 = :(begin v = copy(x); w = r8i_double2(v, x[1]); w[1] = 9.0; v[1] + 10w[1] + w[2] end),
    ret_pos = :(begin v = copy(x); w = r8i_pos(v); w[1] = 9.0; v[1] + 10w[1] + w[3] end),
    ret_pos2 = :(begin v = abs.(x); w = r8i_pos(v); w[1] = 9.0; v[1] + 10w[1] + w[3] end),
    ret_vec = :(begin v = copy(x); w = r8i_as_vec(v); w[1] = 9.0; v[1] + 10w[1] end),
    ret_inner = :(begin v = copy(x); a = r8i_inner!(v, x[3]); a + v[1] end),
    ret_inner2 = :(begin v = copy(x); a = r8i_inner!(v, x[1]); a + v[1] end),
    ret_operand = :(begin v = copy(x); w = r8i_double(v, x[3]); a = v[1] + r8i_nine!(w) + v[1]; a end),
    ret_block = :(begin v = copy(x); w = (begin r8i_double(v, x[3]) end); w[1] = 9.0; v[1] end),
    ret_tuple = :(begin v = copy(x); w, n = r8i_double(v, x[3]), 1; w[1] = 9.0; v[1] + n end),
    ret_loop = :(begin v = copy(x); for i in 1:2; w = r8i_double(v, x[3]); w[i] = 9.0; end; v[1] + v[2] end),
    ret_param = :(begin w = r8i_double(x, x[3]); w[1] = 9.0; x[2] + 10w[1] end),
    # other names in a let
    let_sort_w = :(begin v = Float64[]; for q in x; push!(v, q); end; let w = v; sort!(w); end; v[1] end),
    name_sort = :(begin v = Float64[]; for q in x; push!(v, q); end; w = v; sort!(w); v[1] end),
    let_sort_a = :(begin v = copy(x); let v = v; sort!(v); end; v[1] end),
    let_sort_aw = :(begin v = copy(x); let w = v; sort!(w); end; v[1] end),
    let_fill = :(begin v = copy(x); let v = v; fill!(v, 3.0); end; v[1] end),
    let_dot = :(begin v = copy(x); let v = v; v .= 3.0; end; v[1] end),
    let_unique = :(begin v = Float64[]; for q in x; push!(v, q); push!(v, q); end; let v = v; unique!(v); end; length(v) + v[2] end),
    tidy = :(begin v = Float64[]; push!(v, x[1]); w = r8i_tidy(v); sum(w) + 10length(v) end),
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

runall(bodies, (:H, :P, :D), :r8i)
end

error("compare the verdicts with main")
