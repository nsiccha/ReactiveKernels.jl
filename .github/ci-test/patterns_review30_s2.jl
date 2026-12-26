module R11s2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable s2_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable s2_dev2(a) = begin b = a .- a[1]; b[2] = 0.0; sum(b) end
@traceable s2_sorted(a) = begin a = sort(a); a[1] = 0.0; push!(a, 1.0); sum(a) end
@traceable s2_med!(a) = begin sort!(a); (a[2] + a[3]) / 2 end
@traceable s2_grow!(a) = begin push!(a, 1.0); nothing end
@traceable s2_two(a, b) = begin a = a .+ b; a[1] = 0.0; sum(a) end
grow(d) = begin
    e = foldr((k, inner) -> :(for $(Symbol(:q, k)) in $(Symbol(:v, k)); s += $(Symbol(:q, k)); $inner; length($(Symbol(:v, k))) < 2 && s2_grow!($(Symbol(:v, k))); end), 1:d; init = :(s += 1.0))
    Expr(:block, [:($(Symbol(:v, k)) = $k .* x[1:1]) for k in 1:d]..., :(s = 0.0), e, :(s + length(v1)))
end
bodies = (
    devkeep = :(begin rows = [2 .* x, 3 .* x]; y = s2_dev.(rows); y[1] + 10y[2] + rows[1][1] + rows[2][2] end),
    devkeepc = :(begin rows = [2 .* x, 3 .* x]; y = [s2_dev(r) for r in rows]; y[1] + 10y[2] + rows[1][1] + rows[2][2] end),
    devkeepm = :(begin rows = [2 .* x, 3 .* x]; y = map(s2_dev, rows); y[1] + 10y[2] + rows[1][1] + rows[2][2] end),
    devkeep1 = :(begin r = 2 .* x; y = s2_dev(r); y + r[1] + 10r[2] end),
    dev2keep = :(begin rows = [2 .* x, 3 .* x]; y = s2_dev2.(rows); y[1] + 10y[2] + rows[1][1] + rows[2][2] end),
    sortkeep = :(begin rows = [2 .* x, 3 .* x]; y = s2_sorted.(rows); y[1] + 10y[2] + rows[1][1] + rows[2][2] end),
    twokeep = :(begin rows = [2 .* x, 3 .* x]; w = 5 .* x; y = s2_two.(rows, Ref(w)); y[1] + 10y[2] + rows[1][1] + w[1] end),
    twokeep2 = :(begin rows = [2 .* x, 3 .* x]; more = [4 .* x, 5 .* x]; y = s2_two.(rows, more); y[1] + 10y[2] + rows[1][1] + more[2][1] end),
    lamkeep = :(begin rows = [2 .* x, 3 .* x]; y = (r -> begin r = r[1:2]; r[1] = 0.0; sum(r); end).(rows); y[1] + 10y[2] + rows[1][1] + rows[2][1] end),
    medgone = :(begin rows = [2 .* x, 3 .* x]; y = s2_med!.(rows); y[1] + 10y[2] end),
    medtmp = :(sum(s2_med!.([2 .* x, 3 .* x]))),
    medkeep = :(begin rows = [2 .* x, 3 .* x]; y = s2_med!.(rows); y[1] + 10y[2] + rows[1][1] end),
    medother = :(begin a = 2 .* x; rows = [a, 3 .* x]; y = s2_med!.(rows); y[1] + 10y[2] + a[1] end),
    medtwice = :(begin a = 2 .* x; y = s2_med!.([a, a .+ 1]); y[1] + 10y[2] + a[1] end),
    medarg = :(begin rows = [x[1:4] for k in 1:2]; y = s2_med!.(rows); y[1] + x[1] end),
    medloop = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for k in 1:2; s += sum(s2_med!.(rows)) + k * rows[1][1]; end; s end),
    grow4 = grow(4), grow7 = grow(7), grow10 = grow(10),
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

runall(bodies, (:H,), :r11s2)
end

error("compare the verdicts with main")
