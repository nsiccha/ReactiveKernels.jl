module R14A
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
bodies = (;
    all = :(begin v = Float64[]; for q in x; push!(v, q); end; let v = v; sort!(v); end; w = copy(v); let w = copy(w); push!(w, 50.0); end; let w = w; w[2] = 7.0; end; v[1] + 10v[4] + 100w[2] + length(w) end),
    no_push = :(begin v = Float64[]; for q in x; push!(v, q); end; w = copy(v); let w = w; w[2] = 7.0; end; v[1] + 10v[4] + 100w[2] + length(w) end),
    no_copy = :(begin w = Float64[]; for q in x; push!(w, q); end; let w = copy(w); push!(w, 50.0); end; let w = w; w[2] = 7.0; end; 100w[2] + length(w) end),
    plain = :(begin w = copy(x); let w = copy(w); w[1] = 50.0; end; let w = w; w[2] = 7.0; end; 100w[2] + w[1] end),
    plain_push = :(begin w = copy(x); let w = copy(w); push!(w, 50.0); end; let w = w; w[2] = 7.0; end; 100w[2] + w[1] end),
    plain_only = :(begin w = copy(x); let w = w; w[2] = 7.0; end; 100w[2] + w[1] end),
    twice = :(begin w = copy(x); let w = w; w[2] = 7.0; end; let w = w; w[1] = 3.0; end; 100w[2] + w[1] end),
    new_name = :(begin w = copy(x); let u = copy(w); push!(u, 50.0); end; let u = w; u[2] = 7.0; end; 100w[2] + w[1] end),
    new_let = :(begin w = copy(x); let u = w; u[2] = 7.0; end; 100w[2] + w[1] end),
    zero_then = :(begin w = copy(x); let w = zeros(2); w[1] = 50.0; end; let w = w; w[2] = 7.0; end; 100w[2] + w[1] end),
    nested = :(begin w = copy(x); let w = w; let w = w; w[2] = 7.0; end; w[1] = 2.0; end; 100w[2] + w[1] end),
    nested_copy = :(begin w = copy(x); let w = w; let w = copy(w); w[2] = 7.0; end; w[1] = 2.0; end; 100w[2] + w[1] end),
    inner_then = :(begin w = copy(x); let w = w; w[2] = 7.0; w = copy(w); w[1] = 9.0; end; 100w[2] + w[1] end),
    loop_let = :(begin w = copy(x); for i in 1:2; let w = w; w[i] += 7.0; end; end; 100w[2] + w[1] end),
    loop_both = :(begin w = copy(x); for i in 1:2; let w = copy(w); w[i] = 0.0; end; let w = w; w[i] += 7.0; end; end; 100w[2] + w[1] end),
    dotted = :(begin w = copy(x); let w = copy(w); w[1] = 50.0; end; let w = w; w .= 2 .* w; end; 100w[2] + w[1] end),
    twist = :(begin a = copy(x); b = 2 .* x; let a = b, b = a; a[1] = 5.0; b[2] = 6.0; end; a[1] + 10a[2] + 100b[1] + 1000b[2] end),
    after_name = :(begin w = copy(x); u = w; let w = copy(w); w[1] = 50.0; end; let w = w; w[2] = 7.0; end; 100w[2] + u[2] end),
    no_let = :(begin w = copy(x); u = copy(w); push!(u, 50.0); u = w; u[2] = 7.0; 100w[2] + w[1] end),
    no_let_unread = :(begin w = copy(x); u = copy(w); push!(u, 50.0); u = w; u[2] = 7.0; 100u[2] + u[1] end),
    no_let_view = :(begin w = copy(x); u = copy(w); push!(u, 50.0); u = view(w, 1:3); w[2] = 7.0; 100u[2] + u[1] end),
    no_let_vec = :(begin w = x * x'; u = copy(x); push!(u, 50.0); u = vec(w); u[2] = 7.0; 100w[2] + u[1] end),
    grown_after_let = :(begin w = Float64[]; let w = x; w[1]; end; push!(w, 3.0); for i in 1:2; push!(w, i); end; sum(w) + length(w) end),
    grown_around_let = :(begin w = Float64[]; for i in 1:3; let w = copy(x); w[i] = 2.0; push!(w, 1.0); w[4]; end; push!(w, x[i]); end; sum(w) + 10length(w) end),
    let_in_loop = :(begin w = copy(x); for i in 1:3; let u = w; u[i] += 1.0; end; let u = Float64[]; push!(u, 1.0); end; end; sum(w) end),
    let_grown_twice = :(begin s = 0.0; for i in 1:3; let u = [x[i]]; push!(u, 1.0); append!(u, x); s += sum(u) * length(u); end; end; s end),
    mask_store = :(begin b = [1x, 2x, 3x]; v = view(b, [true, false, true]); b[3] = 5x; v[2][1] + 10v[1][1] end),
    mask_entry = :(begin b = [1x, 2x, 3x]; v = view(b, [true, false, true]); b[3][1] = 5.0; v[2][1] + 10v[1][1] end),
    mask_through = :(begin b = [1x, 2x, 3x]; v = view(b, x .> 0); v[2] = 5x; b[2][1] + 10b[4 - 1][1] end),
    mask_names = :(begin a = 1x; c = 2x; b = [a, c]; v = view(b, [true, false]); v[1][1] = 5.0; a[1] + 10c[1] end),
    listed = :(begin w = copy(collect(x)); let w = push!(copy(w), 1.0); w[1] = 50.0; end; let w = w; w[2] = 7.0; end; 100w[2] + w[1] end),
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

runall(bodies, (:H, :P, :D), :r14a)
end

error("compare the verdicts with main")
