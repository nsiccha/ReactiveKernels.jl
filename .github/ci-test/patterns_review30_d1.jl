module R9d1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable d1_big(a, b) = a > b ? a : b
@traceable d1_same(a) = a
@traceable d1_or(a, c) = begin if a > c; a = c; end; a end
@traceable d1_set1!(v) = begin v[1] = 9.0; sum(v) end
@traceable d1_half(q) = begin s = 0.0; for a in q; s += a / 2; end; s end
@traceable d1_norm(q) = q ./ sum(abs.(q))
@traceable d1_maybe(q, c) = begin if sum(q) > c; q = q ./ 2; end; q end
@traceable d1_ax(q, a, c) = sum(q .* a) + c
@traceable d1_inner(v, w) = begin y = d1_big.(v, w); v[1] = 9.0; y[1] + 10y[2] + v[1] end
@traceable d1_inner2(v, w) = begin y = d1_same.(v); y[2] = 7.0; v[1] = 9.0; y[1] + 10v[2] + v[1] end
@traceable d1_inner3(r) = begin y = d1_big.(r.a, r.b); z = copy(r.a); z[1] = 4.0; y[1] = 3.0; sum(y) + sum(r.a) + z[1] end
struct D1P; a::Vector{Float64}; b::Vector{Float64}; end
bodies = (
    big = :(begin v = 2 .* x; w = 3 .* x; y = d1_big.(v, w); v[1] = 9.0; y[1] + 10y[2] + v[1] end),
    big_w = :(begin v = 2 .* x; w = 3 .* x; y = d1_big.(v, w); y[1] = 9.0; w[2] = 3.0; v[1] + 10w[2] + y[2] end),
    same = :(begin v = 2 .* x; y = d1_same.(v); v[1] = 9.0; y[1] end),
    same_ref = :(begin v = 2 .* x; y = d1_or.(v, 1.0); v[1] = 9.0; y[2] = 4.0; y[1] + 10v[2] end),
    same_call = :(begin v = 2 .* x; y = d1_same.(v); y2 = d1_same.(y); d1_set1!(v); d1_set1!(y); y2[1] + y[1] + v[1] end),
    inner = :(d1_inner(2 .* x, 3 .* x)),
    inner2 = :(d1_inner2(2 .* x, 3 .* x)),
    inner3 = :(d1_inner3((a = 2 .* x, b = 3 .* x))),
    inner4 = :(d1_inner3(D1P(2 .* x, 3 .* x))),
    lam = :(begin v = 2 .* x; w = 3 .* x; y = ((a, b) -> a > b ? a : b).(v, w); v[1] = 9.0; y[1] = 5.0; y[2] + v[1] end),
    lam2 = :(begin v = 2 .* x; f = (a, b) -> a > b ? a : b; y = f.(v, w = 3 .* x); v[1] = 9.0; y[1] end),
    loc = :(begin v = 2 .* x; f(a) = a; y = f.(v); v[1] = 9.0; y[1] end),
    tern = :(begin v = 2 .* x; y = ifelse.(v .> 1, v, 0.0); v[2] = 9.0; y[2] end),
    maxm = :(begin v = 2 .* x; y = max.(v, 0.5); v[2] = 9.0; y[1] = 8.0; y[2] + v[1] end),
    pow = :(begin v = 2 .* x; y = clamp.(d1_same.(v), 0, 1); v[2] = 9.0; y[1] = 8.0; y[2] + v[1] end),
    matr = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; B = d1_same.(A); A[1, 2] = 9.0; C = d1_big.(A, x); C[1, 1] = 5.0; B[1, 2] + 10C[1, 2] + A[1, 1] end),
    loop = :(begin v = 2 .* x; s = 0.0; for i in 1:3; y = d1_big.(v, i); v[i] = 9.0; s = 2s + y[i]; end; s + sum(v) end),
    loop2 = :(begin v = 2 .* x; y = v; for i in 1:3; y = d1_same.(y); y[i] += 1.0; end; sum(v) + 10sum(y) end),
    loop3 = :(begin v = 2 .* x; for i in 1:3; w = d1_big.(v, i); w[i] = 0.5; v = w; end; sum(v) end),
    ints = :(begin v = [1, 2, 3]; y = d1_same.(v); v[1] = 9; y[2] = 5; y[1] + 10v[2] + x[1] end),
    ints2 = :(begin v = [1, 2, 3]; w = d1_big.(v, 2); w[1] = 9; u = Float64.(v); u[1] = 8.0; v[1] + 10w[1] + u[1] + x[1] end),
    f32 = :(begin v = Float32[1, 2, 3]; y = d1_same.(v); v[1] = 9; y[2] = 5; Float64(y[1] + 10v[2]) + x[1] end),
    tup = :(begin v = 2 .* x; w = 3 .* x; t = d1_same.((v, w)); v[1] = 9.0; t[1][1] + t[2][2] end),
    tup2 = :(begin t = d1_same.((x[1], x[2])); t[1] + 10t[2] end),
    vect = :(begin v = 2 .* x; w = 3 .* x; t = d1_same.([v, w]); v[1] = 9.0; t[1][1] + t[2][2] end),
    sumr = :(begin rows = [2 .* x, 3 .* x]; y = sum.(rows); rows[1][1] = 9.0; y[1] + 10rows[1][1] end),
    halfr = :(begin rows = [2 .* x, 3 .* x]; y = d1_half.(rows); rows[1][1] = 9.0; y[1] + 10rows[1][1] end),
    normr = :(begin rows = [2 .* x, 3 .* x]; y = d1_norm.(rows); rows[1][1] = 9.0; y[1][1] = 4.0; y[1][1] + y[2][1] + 10rows[1][1] end),
    axr = :(begin rows = [2 .* x, 3 .* x]; a = 4 .* x; y = d1_ax.(rows, Ref(a), 2); a[1] = 9.0; y[1] = 4.0; y[1] + y[2] + a[1] end),
    axr2 = :(begin rows = [2 .* x, 3 .* x]; a = 4 .* x; y = d1_ax.(rows, (a,), [1.0, 2.0]); y[1] + y[2] + a[1] end),
    mayr = :(begin rows = [2 .* x, 3 .* x]; y = d1_maybe.(rows, 8.0); y[1][1] + 10y[2][1] end),
    mayr2 = :(begin rows = [2 .* x, 3 .* x]; y = d1_maybe.(rows, 8.0); y[2][1] = 4.0; y[1][1] + 10rows[1][1] end),
    mayr3 = :(begin rows = [2 .* x, 3 .* x]; y = d1_maybe.(rows, 8.0); rows[1][1] = 4.0; y[1][1] + 10rows[1][1] end),
    mayr4 = :(begin rows = [2 .* x, 3 .* x]; rows = d1_maybe.(rows, 8.0); rows[1][1] = 4.0; rows[1][1] + 10rows[2][1] end),
    colr = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; y = sum.(eachcol(A)); A[1, 1] = 9.0; y[1] + 10A[1, 1] end),
    slice = :(begin v = 2 .* x; y = d1_big.(v[1:2], v[3:4]); v[1] = 9.0; y[1] = 5.0; y[2] + v[1] + v[2] end),
    vieww = :(begin v = 2 .* x; y = d1_same.(view(v, 1:2)); v[1] = 9.0; y[2] = 5.0; y[1] + v[2] end),
    record = :(begin v = 2 .* x; r = (a = v, b = 2.0); y = d1_same.(r.a); y[1] = 5.0; v[2] = 9.0; r.a[1] + 10r.a[2] + y[2] end),
    dict = :(begin d = Dict(:a => 2 .* x); y = d1_same.(d[:a]); y[1] = 5.0; d[:a][1] + y[1] end),
    listy = :(begin v = Float64[]; for q in x; push!(v, q); end; y = d1_same.(v); push!(v, 1.0); y[1] = 5.0; sum(v) + sum(y) end),
    listy2 = :(begin v = Float64[]; for q in x; push!(v, q); end; y = d1_big.(v, 0.0); push!(y, 1.0); v[1] = 5.0; sum(v) + sum(y) end),
    sorty = :(begin v = 2 .* x; y = d1_same.(v); sort!(y); y[1] + 10v[1] + v[4] end),
    refw = :(begin v = 2 .* x; y = d1_same.(v .+ 0.0); d1_set1!(y) + v[1] end),
    acc = :(begin v = 2 .* x; v .= d1_big.(v, 1.0); w = v; w[1] = 9.0; sum(v) end),
    idx = :(begin v = 2 .* x; y = getindex.(Ref(v), [1, 2]); v[1] = 9.0; y[2] = 4.0; y[1] + v[2] end),
    idx2 = :(begin rows = [2 .* x, 3 .* x]; y = getindex.(rows, 1); rows[1][1] = 9.0; y[2] = 4.0; y[1] + rows[2][1] end),
    idx3 = :(begin rows = [2 .* x, 3 .* x]; y = first.(rows); rows[1][1] = 9.0; y[2] = 4.0; y[1] + rows[2][1] end),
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

runall(bodies, (:H, :P, :D), :r9d1)
end

error("compare the verdicts with main")
