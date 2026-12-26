module R8C1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float32}; const X = Float32[0.1, 1.3, -0.25, 2.7]
@traceable r8l_times(c, t) = c * t
@traceable r8l_default(t, c = pi) = c * t
bodies = (
    push_ints = :(begin rows = Vector{Float64}[]; push!(rows, [1, 2]); rows[1][1] += 0.5; rows[1][1] end),
    push_ints_read = :(begin rows = Vector{Float64}[]; push!(rows, [1, 2]); rows[1][1] / 4 end),
    push_wide = :(begin rows = Vector{Float32}[]; push!(rows, x .* 0.1); rows[1][1] end),
    int_entry = :(begin v = [9, 2]; x[1] + v[1] end),
    int_length = :(begin n = length(x); x[1] + n end),
    int_count = :(x[1] + count(q -> q > 0, x)),
    pi_argument = :(r8l_times(pi, x[1])),
    pi_default = :(r8l_default(x[1])),
    pi_tuple = :(begin t = (pi, 1f0); t[1] * x[1] end),
    pi_pair = :(begin a, b = pi, x[1]; a * b end),
    pi_pair_loop = :(begin a, b = pi, x[1]; for i in 1:2; a, b = b, a; end; a * b end),
    pi_vector = :(begin v = [pi, 1f0]; v[1] * x[1] end),
    pi_after = :(begin c = pi; for i in 1:3; c = c * 2; end; c + x[1] end),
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

runall(bodies, (:H, :D), :r8l)
end

error("compare the verdicts with main")
