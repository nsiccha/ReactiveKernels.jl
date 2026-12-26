module R13A
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r11_longer!(v, t) = begin push!(v, t); nothing end
@traceable r11_swap!(r) = begin r[1], r[2] = r[2], r[1]; nothing end
@traceable r12_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable r12_own(q) = begin q = copy(q); q[1] = 9.0; sum(q) end
@traceable r12_twice!(q, t) = begin q .*= t; nothing end
@traceable r12_scaled(q, t) = q .* t
@traceable r12_pick(a, b, c) = c ? a : b
@traceable r12_at(v, i) = v[i]
bodies = (;
    owned = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] = 1.0; y = r12_nine!.(rows); rows[1][1] + y[1] + 10y[2] end),
    owned_alias = :(begin a = 2 .* x; rows = [a, 3 .* x]; rows[1][2] = 1.0; y = r12_nine!.(rows); a[1] + rows[1][1] + 10y[2] end),
    owned_row = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] = 1.0; r = rows[1]; y = r12_nine!.(rows); r[1] + rows[1][1] + 10y[2] end),
    fresh = :(begin c = [copy(x) for k in 1:2]; y = r12_nine!.(c); c[1][1] + y[1] + 10y[2] end),
    fresh_alias = :(begin c = [copy(x) for k in 1:2]; r = c[2]; y = r12_nine!.(c); r[1] + c[1][1] + y[1] + 10y[2] end),
    fresh_dot = :(begin rows = [2 .* x, 3 .* x]; c = copy.(rows); y = r12_nine!.(c); rows[1][1] + c[1][1] + 10y[2] end),
    fresh_unread = :(begin rows = [2 .* x, 3 .* x]; y = r12_nine!.(copy.(rows)); y[1] + 10y[2] end),
    view_dot = :(begin rows = [2 .* x, 3 .* x]; y = view.(rows, Ref(1:2)); rows[1][1] = 9.0; y[1][1] + 10y[2][2] end),
    view_dot_read = :(begin rows = [2 .* x, 3 .* x]; y = view.(rows, Ref(1:2)); y[1][1] + 10y[2][2] end),
    vec_dot = :(begin rows = [2 .* x, 3 .* x]; y = vec.(rows); y[2][1] = 9.0; rows[2][1] + 10y[2][2] end),
    copy_dot = :(begin rows = [2 .* x, 3 .* x]; y = copy.(rows); y[2][1] = 9.0; rows[2][1] + 10y[2][1] end),
    numbers_identity = :(begin v = 2 .* x; y = identity.(v); y[1] = 9.0; v[1] + 10y[1] end),
    numbers_lambda = :(begin v = 2 .* x; y = (q -> q).(v); y[1] = 9.0; v[1] + 10y[1] end),
    numbers_clamp = :(begin v = 2 .* x; y = clamp.(v, 0.0, 2.0); y[1] = 9.0; v[1] = 7.0; v[1] + 10y[1] end),
    numbers_helper = :(begin v = 2 .* x; y = r12_pick.(v, 1.0, x .> 0); y[1] = 9.0; v[2] = 7.0; v[1] + 10y[2] end),
    numbers_ifelse = :(begin v = 2 .* x; y = ifelse.(x .> 0, v, 0.0); y[1] = 9.0; v[2] = 7.0; v[1] + 10y[2] end),
    numbers_max = :(begin v = 2 .* x; y = max.(v, x); v[2] = 7.0; y[2] + v[1] end),
    numbers_ref = :(begin v = 2 .* x; y = r12_at.(Ref(v), [1, 2]); v[2] = 7.0; y[2] = 3.0; y[2] + v[1] + y[1] end),
    numbers_ref_write = :(begin v = 2 .* x; y = r12_at.(Ref(v), [1, 2]); y[1] = 3.0; v[1] + y[1] end),
    numbers_op = :(begin v = 2 .* x; y = v .+ 1; y[1] = 3.0; v[1] = 8.0; v[1] + y[1] end),
    numbers_self = :(begin v = 2 .* x; v = identity.(v); v[1] = 3.0; v[1] + v[2] end),
    numbers_loop = :(begin v = 2 .* x; for i in 1:3; y = identity.(v); y[1] += 3.0; v = abs.(y); end; v[1] + v[2] end),
    matrix_identity = :(begin A = x * x'; B = identity.(A); B[1, 2] = 9.0; A[1, 2] + 10B[1, 2] end),
    zipped = :(begin rows = [2 .* x, 3 .* x]; y = ((q, t) -> q .* t).(rows, [2.0, 3.0]); y[1][1] = 5.0; rows[1][1] + y[1][1] + 10y[2][2] end),
    tuple_dot = :(begin rows = [2 .* x, 3 .* x]; y = tuple.(rows, [1.0, 2.0]); rows[1][1] = 9.0; y[1][1][1] + 10y[2][2] end),
    length_dot = :(begin rows = [2 .* x, 3 .* x]; y = length.(rows); y[1] = 7; rows[1][1] = 9.0; y[1] + rows[1][1] end),
    sum_dot = :(begin rows = [2 .* x, 3 .* x]; y = sum.(rows); rows[1][1] = 9.0; y[1] = 1.0; y[1] + y[2] + rows[1][1] end),
    first_dot = :(begin rows = [[2 .* x], [3 .* x]]; y = first.(rows); y[1][1] = 9.0; rows[1][1][1] + 10y[2][2] end),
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

runall(bodies, (:H, :P, :D), :r13a)
end

error("compare the verdicts with main")
