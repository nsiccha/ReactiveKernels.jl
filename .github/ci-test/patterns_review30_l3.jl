module R9l3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable l3_bump!(a, i) = begin a[i] += 1.0; nothing end
@traceable l3_zero!(a) = begin a[end] = 0.0; nothing end
@traceable l3_scale!(a, c) = begin for i in eachindex(a); a[i] *= c; end; a end
@traceable l3_push!(a, c) = begin push!(a, c); nothing end
@traceable l3_id(a) = a
@traceable l3_letv(v) = begin s = 0.0; let v = 2 .* v; v[1] = 9.0; s = sum(v); end; s + v[1] end
@traceable l3_letgrow(v) = begin w = copy(v); let w = w; push!(w, 1.0); end; sum(w) + length(w) end
@traceable l3_run(v, n) = begin y = copy(v); for i in 1:length(y); z = copy(y); l3_scale!(z, 0.5); if sum(z) < n; y = z; end; end; y end
@traceable l3_run2(v, n) = begin y = 1.0 .* v; for i in 1:length(y); if sum(y) > n; y = 0.5 .* y; end; l3_scale!(y, 0.9); end; y end
bodies = (
    # the same loops: header `1:n` names no array, `1:length(y)` does
    ctl_n = :(begin y = 1.0 .* x; n = length(y); for i in 1:n; if sum(y) > 1; y = 0.5 .* y; end; l3_scale!(y, 0.9); end; sum(y) end),
    ctl_len = :(begin y = 1.0 .* x; for i in 1:length(y); if sum(y) > 1; y = 0.5 .* y; end; l3_scale!(y, 0.9); end; sum(y) end),
    ctl_ncopy = :(begin v = 2 .* x; n = length(v); for i in 1:n; v = copy(v); v[i] += 1.0; end; sum(v) + v[2] end),
    ctl_lencopy = :(begin v = 2 .* x; for i in 1:length(v); v = copy(v); v[i] += 1.0; end; sum(v) + v[2] end),
    ctl_nmat = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; n = size(A, 2); for j in 1:n; A = copy(A); A[1, j] = 5.0; end; sum(A) end),
    ctl_lenmat = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; for j in 1:size(A, 2); A = copy(A); A[1, j] = 5.0; end; sum(A) end),
    ctl_ngrow = :(begin v = Float64[]; push!(v, 1.0); n = 2; for i in 1:n; v = copy(v); push!(v, x[i]); end; sum(v) + 10length(v) end),
    ctl_lengrow = :(begin v = Float64[]; push!(v, 1.0); for i in 1:length(v)+1; v = copy(v); push!(v, x[i]); end; sum(v) + 10length(v) end),
    ctl_lengrow2 = :(begin v = 2 .* x; n = length(v); for i in 1:n; if i > 2; v = v[1:2]; end; l3_push!(v, 1.0); end; sum(v) + 10length(v) end),
    ctl_x = :(begin v = 2 .* x; for i in eachindex(x); if x[i] > 1; v = v ./ 2; end; l3_bump!(v, i); end; sum(v) + 10v[2] end),
    hrun = :(sum(l3_run(x, 2.0))),
    hrun2 = :(sum(l3_run2(x, 2.0))),
    # `let`
    let_arr = :(begin v = 2 .* x; let v = v; v[1] = 9.0; end; v[1] + v[2] end),
    let_arr2 = :(begin v = 2 .* x; let w = v; w[1] = 9.0; end; v[1] + v[2] end),
    let_arr3 = :(begin v = copy(x); let v = v; v[1] = 9.0; end; v[1] + v[2] end),
    let_arr4 = :(begin v = copy(x); let v = v; l3_zero!(v); end; v[4] + v[2] end),
    let_new = :(begin v = 2 .* x; s = 0.0; let v = 3 .* v; v[1] = 9.0; s = sum(v); end; s + v[1] end),
    let_help = :(l3_letv(x)),
    let_grow = :(l3_letgrow(x)),
    let_grow2 = :(begin v = Float64[]; for i in 1:3; push!(v, x[i]); let v = copy(v); push!(v, 9.0); end; end; sum(v) + 10length(v) end),
    let_grow3 = :(begin v = Float64[]; s = 0.0; for i in 1:3; push!(v, x[i]); let v = 2 .* x; s += sum(v) + length(v); end; end; s + sum(v) + 10length(v) end),
    let_grow4 = :(begin v = Float64[]; s = 0.0; for i in 1:3; let v = 2 .* v; push!(v, x[i]); s += sum(v) + length(v); end; push!(v, x[i]); end; s + sum(v) + 10length(v) end),
    let_two = :(begin v = Float64[1.0]; w = Float64[2.0, 3.0]; push!(v, 0.5); push!(w, 0.5); let v = w, w = v; push!(v, 7.0); push!(w, 8.0); end; sum(v) + 10sum(w) + 100length(w) end),
    let_swap = :(begin v = 2 .* x; w = 3 .* x; r = let v = w, w = 2 .* v; v[1] + 10w[1]; end; r + v[1] end),
    let_fun = :(begin v = Float64[]; push!(v, x[1]); f = let v = v; t -> t + v[1]; end; push!(v, 5.0); f(2.0) + length(v) end),
    let_fun2 = :(begin v = Float64[]; push!(v, x[1]); f = let v = v; t -> t + sum(v); end; push!(v, 5.0); f(2.0) + length(v) end),
    let_fun3 = :(begin v = 2 .* x; f = let v = v; t -> t + sum(v); end; v[1] = 5.0; f(2.0) end),
    let_branch = :(begin v = Float64[]; for q in x; let v = v; q > 1 && push!(v, q); end; end; sum(v) + 10length(v) end),
    let_loopvar = :(begin s = 0.0; for i in 1:3; let i = 2i, u = x[i]; s += i * u; end; s += i; end; s end),
    let_pi = :(begin c = pi; s = let c = c; 2c + x[1]; end; s + c end),
    let_truth = :(begin c = true; s = let c = c; c ? x[1] : x[2]; end; s end),
    let_tup = :(begin t = (x[1], 2 .* x); s = let t = t; t[1] + t[2][2]; end; s end),
    let_rows = :(begin rows = [2 .* x, 3 .* x]; let rows = rows; rows[1] = 5 .* x; end; rows[1][1] + rows[2][1] end),
    let_rows2 = :(begin rows = [2 .* x, 3 .* x]; let r = rows[1]; r[1] = 7.0; end; rows[1][1] + rows[2][1] end),
    let_rows3 = :(begin rows = Vector{Float64}[]; for i in 1:2; push!(rows, i .* x); end; let rows = rows; push!(rows, 5 .* x); end; rows[3][1] + length(rows) end),
    # growing under another name
    grow_alias = :(begin v = Float64[]; w = v; push!(w, x[1]); push!(v, x[2]); sum(w) + 10length(v) end),
    grow_alias2 = :(begin v = 2 .* x; w = copy(v); push!(w, 1.0); v[1] = 9.0; sum(w) + sum(v) end),
    grow_part = :(begin v = 2 .* x; w = v[1:2]; push!(w, 1.0); v[1] = 9.0; sum(w) + sum(v) end),
    grow_part2 = :(begin v = 2 .* x; w = Float64[]; for i in 1:2; w = v[1:i]; push!(w, 1.0); w[1] = 4.0; v[2] = 9.0; end; sum(w) + sum(v) end),
    grow_part3 = :(begin v = 2 .* x; w = v; for i in 1:2; w = w .+ 1; push!(w, 1.0); w[1] = 4.0; end; sum(w) + sum(v) end),
    grow_part4 = :(begin v = 2 .* x; w = Float64[]; for i in 1:2; w = i > 1 ? v[1:2] : 3 .* v; push!(w, 1.0); end; w[1] = 4.0; sum(w) + sum(v) end),
    grow_vec = :(begin v = Float64[]; push!(v, x[1]); w = push!(vec(v), 3.0); sum(w) + 10length(v) end),
    grow_conv = :(begin v = Float64[]; push!(v, x[1]); w = push!(convert(Vector{Float64}, v), 3.0); sum(w) + 10length(v) end),
    grow_float = :(begin v = Float64[]; push!(v, x[1]); w = push!(float(v), 3.0); sum(w) + 10length(v) end),
    grow_id = :(begin v = Float64[]; push!(v, x[1]); w = push!(l3_id(v), 3.0); sum(w) + 10length(v) end),
    grow_tern = :(begin v = Float64[]; push!(v, x[1]); u = [4.0]; w = push!(x[1] > 0 ? v : u, 3.0); sum(w) + 10length(v) end),
    grow_slice = :(begin v = Float64[]; push!(v, x[1]); w = push!(v[1:1], 3.0); w2 = append!(reverse(v), v); w3 = push!(sort(v), 1.0); sum(w) + sum(w2) + sum(w3) + 10length(v) end),
    grow_filter = :(begin v = Float64[]; for q in x; push!(v, q); end; w = push!(filter(q -> q > 0, v), 3.0); w2 = push!([2q for q in v], 1.0); w3 = push!(vcat(v, v), 1.0); sum(w) + sum(w2) + sum(w3) + 10length(v) end),
    grow_f64 = :(begin v = Float64[]; push!(v, x[1]); w = push!(Float64.(v), 3.0); w2 = push!(collect(v), 3.0); w3 = push!(v[v .> 0], 2.0); sum(w) + sum(w2) + sum(w3) + 10length(v) end),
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

runall(bodies, (:H,), :r9l3)
end

error("compare the verdicts with main")
