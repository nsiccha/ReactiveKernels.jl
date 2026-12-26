module R7B2
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r7h_corner(A) = begin A[1, 2] = 9.0; A[2, 1] end
@traceable r7h_put!(q, k, a) = begin q[k] = a; 7.0 end
@traceable r7h_one!(q, a) = begin t = identity(q); t[1] = a; 7.0 end
@traceable r7h_split!(q, a) = begin t, n = q, 1; t[1] = a; 7.0 end
@traceable r7h_m!(r, a, i::Float64) = begin r[1] = a; 7.0 end
@traceable r7h_m!(r, a, i::Int64) = 7.0
@traceable r7h_log(b, x) = log(b, x)
const AA = :(A = [x[i] * j for i in 1:4, j in 1:2])
m(src, el = :(q[1] * q[2]), i = :(r7h_corner(A))) = :(begin $AA; sum($el for q in $src; init = $i) end)
r(s...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), s...)
bodies = (
    ziprows = m(:(zip(eachrow(A), eachrow(A))), :(sum(q[1]) * sum(q[2]))), rowsA = m(:(eachrow(A))), adjA = m(:(eachcol(A'))), vecA = m(:(vec(A)), :q), vecAt = m(:(vec(A')), :q), vecP = m(:(vec(permutedims(A))), :q),
    sliceA = m(:(view(A, 1, :)), :q), sliceA2 = m(:(A[1, :]), :q), selectd = m(:(selectdim(A, 1, 1)), :q), plainA = m(:A, :q), reshA = m(:(reshape(A, 2, 4)), :q), colsA = m(:(eachcol(A)), :(q[1] * q[2])), enumA = m(:(enumerate(eachrow(A))), :(q[1] * sum(q[2]))),
    eager_vec = :(begin $AA; sum(vec(A) .* (1:8)) + sum(vec(A); init = r7h_corner(A)) end), eager_abs = :(begin $AA; sum(abs, vec(A); init = r7h_corner(A)) end), eager_two = :(begin $AA; dotsum(a, b) = sum(a) * b; dotsum(vec(A), r7h_corner(A)) end),
    named_rows = :(begin $AA; R = eachrow(A); sum(q[1] * q[2] for q in R; init = r7h_corner(A)) end),
    rows_later = :(begin $AA; R = eachrow(A); A[1, 2] = 9.0; sum(sum(q) for q in R) end),
    loop_rows_store = :(begin A = zeros(4, 2); for (i, r) in enumerate(eachrow(A)); r .= x[i]; end; A[1, 2] + 10A[2, 1] end),
    loop_rows_store2 = :(begin A = zeros(4, 2); for r in eachrow(A); r[1] = 3.0; end; A[1, 1] + 10A[2, 1] end),
    loop_rows = :(begin $AA; s = 0.0; for r in eachrow(A); s = 2s + sum(r); end; s end),
    rows_collected = :(begin $AA; R = [copy(r) for r in eachrow(A)]; A[1, 1] = 9.0; R[1][1] + A[1, 1] end),
    rows_collected2 = :(begin $AA; R = collect(eachrow(A)); s = sum(R[1]); A[1, 1] = 9.0; s + A[1, 1] end),
    rows_unused_after = :(begin $AA; R = eachrow(A); s = sum(sum(r) for r in R); A[1, 1] = 9.0; s + sum(A) end),
    rows_mapped = :(begin $AA; n = map(r -> sqrt(sum(abs2, r)), eachrow(A)); A ./= n; A[1, 1] + 10A[2, 2] end),
    rows_sums = :(begin $AA; r = sum.(eachrow(A)); A[1, 1] = 9.0; r[1] + A[1, 1] end),
    rows_max = :(begin $AA; r = maximum.(eachrow(A)); A .-= r; A[1, 1] end),
    rows_first = :(begin $AA; r = first(eachrow(A)); s = sum(r); A[1, 1] = 9.0; s + A[1, 1] end),
    rows_zip = :(begin $AA; b = zeros(4); for (k, r) in zip(1:4, eachrow(A)); b[k] = r[1] * r[2]; end; A[1, 1] = 9.0; b[1] + A[1, 1] end),
    rows_comp = :(begin $AA; b = [sum(r) for r in eachrow(A)]; A .-= b; sum(A .* A) end),
    rows_red = :(begin $AA; b = reduce(+, eachrow(A)); A[1, 1] = 9.0; b[1] + A[1, 1] end),
    rows_foreach = :(begin $AA; t = zeros(4); for i in 1:4; t[i] = sum(eachrow(A)[i]); A[i, 1] = 0.0; end; sum(t) + sum(A) end),
    rows_dot = :(begin $AA; w = [dot(r, r) for r in eachrow(A)]; A[:, 1] .= w; A[1, 1] + A[2, 1] end),
    rows_stack = :(begin $AA; B = stack(eachrow(A)); A[1, 1] = 9.0; B[1, 1] + A[1, 1] end),
    live_mat = :(begin $AA; s = 0.0; for q in A; s += q; A[4, 2] = 0.0; end; s end), live_vecA = :(begin $AA; s = 0.0; for q in vec(A); s += q; A[4, 2] = 0.0; end; s end),
    live_v = :(begin v = 2 .* x; s = 0.0; for q in v; s += q; v[4] = 0.0; end; s end),
    shad_put = r(:(put(q, i) = begin q[i] = 5 .* x; 7.0 end), :(i = 1), :(rows[2][1] += put(rows, 2)), :(rows[1][1] + 10rows[2][1] + i)),
    shad_put_r = r(:(put(q, i) = r7h_put!(q, i, 5 .* x)), :(i = 1), :(rows[2][1] += put(rows, 2)), :(rows[1][1] + 10rows[2][1] + i)),
    shad_put_dot = r(:(put(q, i) = begin q[i] = 5 .* x; 7.0 end), :(i = 1), :(rows[2][1:2] .= put(rows, 2)), :(rows[1][1] + 10rows[2][1] + i)),
    shad_cap = r(:(put(i) = begin rows[i] = 5 .* x; 7.0 end), :(i = 1), :(rows[2][1] += put(2)), :(rows[1][1] + 10rows[2][1] + i)),
    shad_cap_later = r(:(put(k) = begin rows[k] = 5 .* x; 7.0 end), :(rows[2][1] += put(2)), :(k = 1), :(rows[1][1] + 10rows[2][1] + k)),
    noshad_cap = r(:(put(k) = begin rows[k] = 5 .* x; 7.0 end), :(rows[2][1] += put(2)), :(rows[1][1] + 10rows[2][1])),
    ident_dot = r(:(rows[1][1:2] .= r7h_one!(rows, 5 .* x)), :(rows[1][1] + 10rows[2][1])), ident_end = r(:(rows[1][end] = r7h_one!(rows, 5 .* x)), :(rows[1][4] + 10rows[2][1])),
    split_dot = r(:(rows[1][1:2] .= r7h_split!(rows, 5 .* x)), :(rows[1][1] + 10rows[2][1])), split_end = r(:(rows[1][end] = r7h_split!(rows, 5 .* x)), :(rows[1][4] + 10rows[2][1])),
    meth_dot = r(:(rows[1][1:2] .= r7h_m!(rows, 5 .* x, 1)), :(rows[1][1] + 10rows[2][1])), meth = r(:(rows[1][2] += r7h_m!(rows, 5 .* x, 1.0)), :(rows[1][2] + 10rows[2][1])),
    ident_local = r(:(put(q) = begin t = identity(q); t[1] = 5 .* x; 7.0 end), :(rows[1][2] += put(rows)), :(rows[1][2] + 10rows[2][1])),
    split_local = r(:(put(q) = begin t, n = q, 1; t[1] = 5 .* x; 7.0 end), :(rows[1][2] += put(rows)), :(rows[1][2] + 10rows[2][1])),
    split_inline = r(:(rows[1][2] += (begin t, n = rows, 1; t[1] = 5 .* x; 7.0 end)), :(rows[1][2] + 10rows[2][1])),
    ident_inline = r(:(rows[1][2] += (begin t = identity(rows); t[1] = 5 .* x; 7.0 end)), :(rows[1][2] + 10rows[2][1])),
    nested_t = r(:(rows[1][2] += (begin ((rows[1], k), l) = ((5 .* x, 1), 2); 7.0 end)), :(rows[1][2] + 10rows[2][1])),
    log_named = :(begin b = 2.0; log(b, x[4]) end), log_helper = :(r7h_log(2.0, x[4])), log_traced = :(log(x[4], x[2])), log_helper_i = :(r7h_log(2, x[4])), log_field = :(begin o = (; b = 2.0); log(o.b, x[4]) end), log_arg = :(begin f = b -> log(b, x[4]); f(2.0) + f(3.0) end),
    log_comp = :(sum([log(b, x[4]) for b in (2.0, 3.0)])), log_expr = :(log(2.0 + 1, x[4])), log_loop = :(begin s = 0.0; for b in 2:3; s += log(b, x[4]); end; s end), log_e = :(log(exp(1.0), x[4])), log_vec = :(log(length(x), x[4])), log_dot_named = :(begin b = 2.0; sum(log.(b, x .+ 1)) end),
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

runall(bodies, (:H, :P, :D), :r7h)
end

error("compare the verdicts with main")
