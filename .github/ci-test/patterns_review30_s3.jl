module R11s3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable s3_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
# the new value shares the caller's array, and the store must reach it
@traceable s3_reshaped(a) = begin a = reshape(a, 4); a[2] = 0.0; sum(a) end
@traceable s3_viewed(a) = begin a = view(a, 1:3); a[2] = 0.0; sum(a) end
@traceable s3_same(a) = a
@traceable s3_named(a) = begin a = s3_same(a); a[2] = 0.0; sum(a) end
@traceable s3_floated(a) = begin a = float(a); a[2] = 0.0; sum(a) end
@traceable s3_picked(a, c) = begin a = c > 1 ? a : 2 .* a; a[2] = 0.0; sum(a) end
@traceable s3_second(a) = begin b = a; a = 2 .* a; b[2] = 0.0; a[1] = 7.0; sum(a) + sum(b) end
@traceable s3_before(a) = begin a[2] = 0.0; a = 2 .* a; a[1] = 7.0; sum(a) end
@traceable s3_branch(a, c) = begin if c > 1; a = 2 .* a; end; a[2] = 0.0; sum(a) end
@traceable s3_twice(a) = begin a = 2 .* a; a[1] = 1.0; a = a .+ 1; a[2] = 0.0; sum(a) end
@traceable s3_loop(a) = begin a = 2 .* a; for i in 1:4; a[i] += i; a = a .+ 1; end; sum(a) end
@traceable s3_grown(a) = begin a = copy(a); push!(a, 5.0); sum(a) end
@traceable s3_grown_same(a) = begin a = s3_same(a); push!(a, 5.0); sum(a) end
@traceable s3_rows(a) = begin a = copy(a); a[1][1] = 9.0; a[1][2] end
@traceable s3_rows_new(a) = begin a = [copy(q) for q in a]; a[1][1] = 9.0; a[1][2] end
@traceable s3_local(a) = begin a = 2 .* a; f!(b) = (b[1] = 0.0); f!(a); sum(a) end
@traceable s3_local_same(a) = begin a = s3_same(a); f!(b) = (b[1] = 0.0); f!(a); sum(a) end
one(f, more...) = :(begin v = 2 .* x; y = $f(v, $(more...)); y + v[1] + 10v[2] + 100length(v) end)
bodies = (
    devrec = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; y = (r -> s3_dev(r.m) * r.s).(rs); y[1] + 10y[2] + rs[1].m[2] end),
    devslice = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s3_dev(A[:, 2]) + s3_dev(view(A, :, 1)) + A[2, 1] end),
    devinput = :(s3_dev(x) + x[2]), devexpr = :(s3_dev(2 .* x .+ 1)),
    deventry = :(begin rows = [2 .* x, 3 .* x]; s3_dev(rows[2]) + rows[2][2] end),
    dev = one(:s3_dev), reshaped = one(:s3_reshaped), viewed = one(:s3_viewed), named = one(:s3_named), floated = one(:s3_floated),
    picked = one(:s3_picked, 2.0), pickednew = one(:s3_picked, 0.5), second = one(:s3_second), before = one(:s3_before), branch = one(:s3_branch, 2.0),
    branchold = one(:s3_branch, 0.5), twice = one(:s3_twice), loop = one(:s3_loop), grown = one(:s3_grown), grownsame = one(:s3_grown_same),
    rows = :(begin r = [2 .* x, 3 .* x]; y = s3_rows(r); y + r[1][1] end), rowsnew = :(begin r = [2 .* x, 3 .* x]; y = s3_rows_new(r); y + r[1][1] end),
    locally = one(:s3_local), locallysame = one(:s3_local_same),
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

runall(bodies, (:H, :P, :D), :r11s3)
end

error("compare the verdicts with main")
