module R8A5
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.1, 1.3, -0.25, 2.7]
@traceable r8e_area(r) = pi * r^2
@traceable r8e_wrap(a) = begin while a > pi; a -= 2pi; end; a end
@traceable r8e_wrap32(a) = begin while a > 1f0; a -= Float32(2pi); end; a end
@traceable r8e_phase(t, c = pi) = c * t
@traceable r8e_nine!(a) = begin a[1] = 9; a[2] end
bodies = (
    area = :(sum(r8e_area.(x))),
    wrap = :(r8e_wrap(x[4] * 3)),
    wrap32 = :(r8e_wrap32(x[4] * 3)),
    phase = :(r8e_phase(x[2]) + r8e_phase(x[1], 2f0)),
    constant = :(begin c = pi; s = 0f0; for q in x; s += c * q; end; s end),
    constant_let = :(begin c = pi; s = let d = c; d * x[1]; end; s + c * x[2] end),
    constant_arg = :(begin c = pi; f = q -> c * q; f(x[1]) + sum(map(f, x)) end),
    constant_if = :(begin c = pi; if x[1] > 0; s = c * x[1]; else; s = x[2]; end; s end),
    constant_tern = :(begin s = x[3] > 0 ? pi * x[1] : x[2]; s end),
    constant_ternary = :(begin c = x[3] > 0 ? Float32(pi) : 1f0; c * x[2] end),
    constant_pick = :(begin c = x[3] > 0 ? pi : 1f0; c * x[2] end),
    constant_pick64 = :(begin c = x[3] > 0 ? pi : 1.0; c * x[2] end),
    constant_pick_e = :(begin c = x[1] > 0 ? pi : ℯ; c * x[2] end),
    constant_nested = :(begin c = pi; for i in 1:2; if i == 2; c = 1.0; end; end; c * x[1] end),
    constant_f32 = :(begin c = Float32(pi); for i in 1:2; c = c / 2; end; c * x[1] end),
    constant_conv = :(begin c = 1.0 * pi; for i in 1:2; c = c / 2; end; c * x[1] end),
    constant_div = :(begin c = pi / 2; for i in 1:2; c -= 1; end; c * x[1] end),
    constant_while = :(begin c = pi; n = 0; while n < 2; n += 1; c = c - 1f0; end; c * x[1] end),
    constant_swap = :(begin a, b = pi, x[1]; for i in 1:2; a, b = b, a; end; a * b end),
    constant_same = :(begin c = pi; for i in 1:3; c = pi; end; c * x[1] end),
    constant_tuple = :(begin t = (pi, 2f0); for i in 1:2; t = (t[1], t[2] + 1); end; t[1] * x[1] + t[2] end),
    constant_tuple2 = :(begin t = (; c = pi, s = 0f0); for i in 1:3; t = (; t.c, s = t.s + t.c * x[i]); end; t.s end),
    constant_vec = :(begin v = [pi, 1f0]; v[1] * x[1] end),
    constant_vec2 = :(begin v = fill(pi, 2); v[1] * x[1] end),
    constant_max = :(begin s = max(pi, x[1]); s * x[2] end),
    constant_and = :(begin c = pi; x[1] > 0 && (c = 2f0); c * x[2] end),
    constant_or = :(begin c = pi; x[1] < 0 || (c = 2.0); c * x[2] end),
    constant_noread = :(begin c = pi; s = c * x[1]; for i in 1:2; c = 1.0; s += c * x[2]; end; s end),
    constant_int = :(begin n = 3; c = pi; for i in 1:n; c = c * 2; end; c + x[1] end),
    constant_fold = :(foldl((a, b) -> a * b, x; init = pi)),
    constant_acc = :(begin acc = pi; for q in x; acc += q; end; acc end),
    constant_acc2 = :(begin acc = ℯ; i = 0; while i < 3; i += 1; acc = acc + x[i]; end; acc end),
    logs = :(begin b = 2; log(b, x[4]) + log(2f0, x[2]) + log(2.0, x[2]) + sum(log.(b, x .+ 2)) end),
    log2s = :(begin b = x[4]; log(b, 8) + log(b, 8f0) + log(b, 8.0) end),
    log_const = :(log(ℯ, x[4]) + log(pi, x[2])),
    log_of = :(log(x[2], pi)),
    ints = :(begin v = [1, 2, 3]; a = r8e_nine!(v) * x[1]; a + v[1] end),
    halves = :(begin v = copy(x); v[1] += 0.1; v .*= 1.1; v[2] / 3 + v[1] end),
    grown = :(begin v = Float32[]; for q in x; push!(v, q * 1.1); end; sum(v) / 3 end),
    grown_rows = :(begin rows = Vector{Float32}[]; for i in 1:3; push!(rows, x .* 0.1); end; f = k -> sum(rows[k]) / 3; f(2) end),
    grown_rows2 = :(begin rows = Vector{Float32}[]; for i in 1:3; r = Float32[]; for j in 1:i; push!(r, x[j] / 3); end; push!(rows, r); end; f = k -> sum(rows[k]) / 3; f(1) + f(3) end),
    grown_i32 = :(begin rows = Vector{Int32}[]; r = Int32[]; push!(r, 2000000000); push!(r, 2000000000); push!(rows, r); f = k -> rows[k][1] + rows[k][2]; f(1) + x[1] end),
    nan_ = :(begin v = Float32[NaN, 1]; push!(v, 2); count(isnan, v) + x[1] end),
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

runall(bodies, (:H, :P, :D), :r8e)
end

error("compare the verdicts with main")
