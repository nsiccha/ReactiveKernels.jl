module R7A5
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r7e_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r7e_softmax!(v, x) = begin v .= [exp(v) for v in x]; v ./= sum(v for v in v); sum(v .* (1:4)) end
bodies = (
    shadow_sum = :(begin v = zeros(4); v .= sum(v for v in x); v[1] end),
    shadow_comp = :(begin v = zeros(4); v .= [2v for v in x]; v[2] + v[1] end),
    shadow_comp_plus = :(begin v = ones(4); v .+= [2v for v in x]; v[2] + v[1] end),
    shadow_part = :(begin v = zeros(4); v[1:2] .= sum(v for v in x); v[2] + v[4] end),
    shadow_part_plus = :(begin v = ones(4); v[1:2] .+= sum(v * v for v in x); v[2] + v[4] end),
    shadow_let = :(begin v = zeros(4); v .= (let v = 2.0; v * x[1] end); v[2] end),
    shadow_map = :(begin v = zeros(4); v .= map(v -> 2v, x); v[2] end),
    shadow_dot_map = :(begin v = zeros(4); v .= (v -> 2v).(x); v[2] end),
    shadow_do = :(begin v = zeros(4); v .= map(x) do v; 2v; end; v[2] end),
    shadow_normal = :(begin p = abs.(x); p ./= sum(p for p in p); p[1] + 10p[2] end),
    shadow_fn = :(r7e_softmax!(zeros(4), x)),
    shadow_do_store = :(begin v = zeros(4); v .= map(x) do q; v2 = 2q; v2 + 1; end; v[2] end),
    shadow_matrix = :(begin A = zeros(2, 2); A[:, 1] .= sum(A for A in x); A[1, 1] + A[1, 2] end),
    shadow_index = :(begin v = zeros(4); i = 2; v[i:3] .= sum(x[i] for i in 1:4); v[2] + 10v[1] end),
    shadow_index1 = :(begin v = zeros(4); i = 2; v[i] += sum(x[i] for i in 1:4); v[2] + 10v[1] end),
    shadow_index_k = :(begin A = zeros(2, 2); for k in 1:2; A[k, :] .= sum(x[k] * k for k in 1:4); end; A[1, 1] + 10A[2, 2] end),
    plain_first = :(begin v = 2 .* x; w = 3 .* x; v[1] = (v = w; 7.0); v[1] + 10w[1] end),
    plain_plus = :(begin v = 2 .* x; w = 3 .* x; u = v; v[1] += (v = w; 7.0); v[1] + 10w[1] + 100u[1] end),
    row_i = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[i] .= (rows[i] = 5 .* x; 7.0); rows[1][2] end),
    row_i2 = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[i] .= (rows[1] = 5 .* x; 7.0); rows[1][2] end),
    row_i3 = :(begin rows = [2 .* x, 3 .* x]; i = 1; rows[1] .= (rows[i] = 5 .* x; 7.0); rows[1][2] end),
    row_part = :(begin rows = [2 .* x, 3 .* x]; rows[1][1:2] .= (rows[1] = 5 .* x; 7.0); rows[1][2] end),
    row_end = :(begin rows = [2 .* x, 3 .* x]; rows[end] .= (rows[end] = 5 .* x; 7.0); rows[2][2] end),
    row_plus = :(begin rows = [2 .* x, 3 .* x]; rows[1] .+= (rows[1] = 5 .* x; 7.0); rows[1][2] end),
    row_alias = :(begin rows = [2 .* x, 3 .* x]; r = rows; rows[1] .= (r[1] = 5 .* x; 7.0); rows[1][2] end),
    row_split = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (begin rows[1], k = 5 .* x, 7.0; k end); rows[1][2] end),
    row_list = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (rows = [5 .* x, 6 .* x]; 7.0); rows[1][2] end),
    row_other = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (rows[2] = 5 .* x; 7.0); rows[1][2] + 10rows[2][2] end),
    row_swap = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end); rows[1][2] + 10rows[2][2] end),
    row_iife = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= (() -> begin rows[1] = 5 .* x; 7.0 end)(); rows[1][2] + 10rows[2][2] end),
    row_dict = :(begin d = Dict(1 => 2 .* x); d[1] .= (d[1] = 5 .* x; 7.0); d[1][2] end),
    row_tuple_elem = :(begin t = (2 .* x, 3 .* x); t[1] .= (t = (5 .* x, x); 7.0); t[1][2] end),
    field_dot = :(begin o = (; v = 2 .* x); o.v .= (o = (; v = 5 .* x); 7.0); o.v[2] end),
    mat_dot = :(begin A = [x[1] x[2]; x[3] x[4]]; A[1, :] .= (A = zeros(2, 2); 7.0); A[1, 1] end),
    mat_old = :(begin A = [x[1] x[2]; x[3] x[4]]; B = A; A[1, :] .= (A = zeros(2, 2); 7.0); A[1, 1] + 10B[1, 1] end),
    dot_old = :(begin v = 2 .* x; u = v; v[2:3] .= (v = 5 .* x; 7.0); v[2] + 10u[2] end),
    dot_whole_old = :(begin v = 2 .* x; u = v; v .= (v = 5 .* x; 7.0); v[2] + 10u[2] end),
    dot_whole_plus = :(begin v = 2 .* x; u = v; v .+= (v = 5 .* x; v); v[2] + 10u[2] end),
    dot_whole_times = :(begin v = 2 .* x; u = v; v .*= (v = 5 .* x; 2.0) .+ v; v[2] + 10u[2] end),
    dot_cond = :(begin v = 2 .* x; u = v; v .= (x[1] > 0 ? (v = 5 .* x; 7.0) : 3.0); v[2] + 10u[2] end),
    dot_loop = :(begin v = 2 .* x; u = v; for i in 1:2; v[1:2] .= (v = i .* x; 7.0); end; v[2] + 10u[2] end),
    len_index = :(begin v = 2 .* x; w = zeros(4); w[1:length(v)] .= r7e_nine(v); w[2] + v[1] end),
    len_index_div = :(begin v = 2 .* x; v[length(v)÷2+1:end] .= r7e_nine(v); v[3] + v[1] end),
    len_index_size = :(begin A = [x[1] x[2]; x[3] x[4]]; v = 2 .* x; A[size(A, 1), 1:size(A, 2)] .= r7e_nine(v); A[2, 2] end),
    len_index_eachindex = :(begin v = 2 .* x; v[eachindex(v)] .= r7e_nine(v); v[3] + v[1] end),
    len_index_val = :(begin k = [1.0, 2.0]; v = zeros(4); v[Int(k[1]):2] .= r7e_nine(k); v[1] + 10v[2] end),
    len_index_first = :(begin v = 2 .* x; w = zeros(20); w[1:Int(first(abs.(v)))] .= r7e_nine(v); w[1] + w[9] end),
    len_index_any = :(begin v = 2 .* x; w = zeros(4); w[1:count(q -> q > 5, v)+1] .= r7e_nine(v); w[1] + 10w[2] end),
    len_index_mask = :(begin v = 2 .* x; w = zeros(4); w[v .> 2] .= r7e_nine(v); w[1] + 10w[2] + 100w[4] end),
    len_index_view = :(begin v = 2 .* x; w = zeros(4); w[1:length(view(v, 1:2))] .= r7e_nine(v); w[1] + 10w[3] end),
    len_grow = :(begin v = Float64[1.0]; w = zeros(4); w[1:length(v)] .= (push!(v, 2.0); 7.0); w[1] + 10w[2] end),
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

runall(bodies, (:H, :P, :D), :r7e)
end

error("compare the verdicts with main")
