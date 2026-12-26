module R7A6
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.1, 1.3, -0.25, 2.7]
@traceable r7f_pow(b, x) = log(b, x)
bodies = (
    loop_c = :(begin c = pi; t = 0.0; for i in 1:3; t += c * x[i]; c = 0.7; end; t end),
    loop_c1 = :(begin c = pi; t = 0.0; for i in 1:3; t += c * x[i]; c = c + 1.0; end; t end),
    loop_mul = :(begin c = pi; for i in 1:3; c = c * x[2]; end; c end),
    loop_f32 = :(begin c = pi; t = 0f0; for i in 1:3; t += c * x[i]; c = 0.7f0; end; t + 0.0 end),
    loop_last = :(begin c = pi; for i in 1:2; c = 0.7f0; end; c * x[1] end),
    loop_zero = :(begin c = pi; for i in 1:0; c = 0.7; end; c * x[1] end),
    if_c = :(begin c = pi; if x[1] > 0; c = 0.7; end; c * x[1] end),
    if_c2 = :(begin c = pi; if x[1] < 0; c = 0.7; end; c * x[1] end),
    if_else = :(begin c = 1.0; if x[1] > 0; c = pi; end; c * x[1] end),
    if_both = :(begin if x[1] > 0; c = pi; else; c = 0.7; end; c * x[1] end),
    while_c = :(begin c = pi; i = 0; while i < 2; i += 1; c = c / 2; end; c * x[2] end),
    loop_reads_only = :(begin c = pi; t = 0.0; for i in 1:3; t += c * x[i]; end; t end),
    loop_two = :(begin c = pi; e = MathConstants.e; t = 0.0; for i in 1:3; t += c * x[i] + e * x[i]; e = e * 1.0; end; t end),
    loop_inner = :(begin t = 0.0; for i in 1:3; c = pi; t += c * x[i]; end; t end),
    loop_inner2 = :(begin t = 0.0; for i in 1:3; c = pi; for j in 1:2; c = c * x[2]; end; t += c * x[i]; end; t end),
    comp_c = :(begin c = pi; v = [c * q for q in x]; c = 2.0; sum(v) + c end),
    tern = :(begin c = x[1] > 0 ? pi : 0.7; c * x[1] end),
    tern32 = :(begin c = x[1] > 0 ? pi : 0.7f0; c * x[1] end),
    neg_loop = :(begin c = -pi; t = 0.0; for i in 1:2; t += c * x[i]; c = c - 1; end; t end),
    max_loop = :(begin c = pi; for i in 1:3; c = max(c, x[i]); end; c * x[1] end),
    log64 = :(log(2.0, x[4])), log64b = :(log(x[4], 2.0)), log32 = :(log(2f0, x[4])), logpi = :(log(pi, x[4])), loge = :(log(MathConstants.e, x[4])), log10i = :(log(10, x[4])), log2i = :(log(2, x[4])),
    logd = :(sum(log.(2.0, x .+ 1))), logd32 = :(sum(log.(2f0, x .+ 1))), logdi = :(sum(log.(2, x .+ 1))), logneg = :(begin b = 2.0; log(b, x[4]) end), logvar = :(r7f_pow(2.0, x[4])), logvar3 = :(r7f_pow(3, x[4])),
    logconst = :(log(2.0, 8.0) * x[1]), logints = :(log(3, 7) * x[1]), logexp = :(log(1 + 1.0, x[4])), log_f64call = :(log(Float64(2), x[4])), log_half = :(log(0.5, x[4])), log_f32call = :(log(Float32(2), x[4])),
    div64 = :(x[1] / Float64(3)), pow64 = :(x[4]^Float64(2)), pow05 = :(x[4]^0.5), pow64neg = :(x[4]^(-Float64(2))), pow_two = :(2.0^x[4]), pow_f = :(Float64(2)^x[4]), sqrt64 = :(sqrt(Float64(2) * x[4]^2)),
    float_big = :(Float64(16777217) * x[1]), f32_f64 = :(Float32(Float64(0.1)) * x[1]), max64 = :(max(Float64(2), x[4])), abs_pow = :(abs(x[3])^Float64(1.5)), clampf = :(clamp(x[4], Float64(0), Float64(1))),
    cap_v32 = :(begin v = copy(x); f = t -> sum(v .* t); push!(v, 0.3); f(1.1f0) + 0.0 end), cap_v32b = :(begin v = copy(x); f = t -> v[end] * v[1] + t; push!(v, 0.3); f(0f0) + 0.0 end),
    dot_rename = :(begin v = copy(x); u = v; v[1:2] .= (v = [0.7, 0.8]; 0.1); u[1] + v[1] end), dot_store = :(begin v = copy(x); v .= 0.1; v[1] + 0.0 end),
    rowstore = :(begin rows = [copy(x), 2 .* x]; rows[1][1:2] .+= 0.1; rows[1][1] + 0.0 end), rowint = :(begin rows = [[1, 2], [3, 4]]; rows[1][1:2] .+= (rows[2][1] = 7; 2); rows[1][2] + 10rows[2][1] + 0.0 end),
    gen32 = :(begin v = copy(x); sum(q for q in view(v, 1:3); init = (v[1] = 0.7; 0f0)) + 0.0 end), gen32b = :(begin v = copy(x); sum(q for q in view(v, 1:3); init = 0.0) end),
    n_init = :(begin n = 2f0; sum(n * q for q in x; init = (n = 3.1; 1.0)) + n end),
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

runall(bodies, (:P, :D), :r7f)
end

error("compare the verdicts with main")
