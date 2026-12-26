module R10u7
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u7_same(a) = a
@traceable u7_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable u7_call(f, q) = f(q)
@traceable u7_apply(f, q) = f(q)
@traceable u7_kw!(q; c = 1.0) = begin q[1] = c; sum(q) end
u7_plain!(q) = (q[1] = 9.0; sum(q))
u7_plain2!(q) = (q[1] = 9.0; q[2])
@traceable u7_grow!(rows) = begin push!(rows, [5.0, 6.0]); nothing end
@traceable u7_row!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable u7_growv!(v) = begin push!(v, 5.0); nothing end
@traceable u7_last!(v) = begin v[end] = 0.0; nothing end
@traceable u7_state(v) = (m = v, n = 1.0)
# `a` gets an array that is the caller's by a way of its own
@traceable u7_i1(a) = begin a = (a, 1)[1]; a[1] = 9.0; a[2] end
@traceable u7_i2(a) = begin a = [a][1]; a[1] = 9.0; a[2] end
@traceable u7_i3(a) = begin a = first([a, 2 .* a]); a[1] = 9.0; a[2] end
@traceable u7_i4(a) = begin a = only([a]); a[1] = 9.0; a[2] end
@traceable u7_i5(a) = begin a = u7_state(a).m; a[1] = 9.0; a[2] end
@traceable u7_i6(a) = begin a = ifelse(a[1] > 0, a, 2 .* a); a[1] = 9.0; a[2] end
@traceable u7_i7(a) = begin a = let b = a; b end; a[1] = 9.0; a[2] end
@traceable u7_i8(a) = begin a = begin b = a; b end; a[1] = 9.0; a[2] end
@traceable u7_i9(a) = begin pick(q) = q; a = pick(a); a[1] = 9.0; a[2] end
@traceable u7_i10(f, a) = begin a = f(a); a[1] = 9.0; a[2] end
@traceable u7_i11(r, a) = begin a = r.f(a); a[1] = 9.0; a[2] end
@traceable u7_i12(a) = begin a = foldl((p, q) -> p, [a, 2 .* a]); a[1] = 9.0; a[2] end
@traceable u7_i13(a) = begin a = map(q -> q, [a])[1]; a[1] = 9.0; a[2] end
@traceable u7_i14(a) = begin a = Dict(1 => a)[1]; a[1] = 9.0; a[2] end
@traceable u7_i15(a) = begin a = something(nothing, a); a[1] = 9.0; a[2] end
@traceable u7_i16(a) = begin a = a[1] > 100 ? 2 .* a : u7_same(a); a[1] = 9.0; a[2] end
@traceable u7_i17(a) = begin a = [q for q in (a, 2 .* a)][1]; a[1] = 9.0; a[2] end
@traceable u7_i18(a) = begin a = getfield((; a = a), :a); a[1] = 9.0; a[2] end
@traceable u7_i19(a) = begin a = identity(vec(a)); a[1] = 9.0; a[2] end
@traceable u7_i20(a) = begin a = last(enumerate([a]) |> collect)[2]; a[1] = 9.0; a[2] end
@traceable u7_i21(a) = begin a = max(a, 0 .* a); a[1] = 9.0; a[2] end
@traceable u7_i22(a) = begin a = get(Dict(1 => 2 .* a), 2, a); a[1] = 9.0; a[2] end
@traceable u7_i23(a) = begin a = reduce((p, q) -> sum(p) > sum(q) ? p : q, [0 .* a, a]); a[1] = 9.0; a[2] end
@traceable u7_i24(a) = begin a = (q -> q)(a); a[1] = 9.0; a[2] end
@traceable u7_i25(a) = begin a = (u7_same ∘ u7_same)(a); a[1] = 9.0; a[2] end
@traceable u7_i26(a) = begin a = a |> u7_same; a[1] = 9.0; a[2] end
@traceable u7_i27(a) = begin a = reduce(vcat, [a]); a[1] = 9.0; a[2] end
@traceable u7_i28(a) = begin a = argmax(sum, [a, 0 .* a]); a[1] = 9.0; a[2] end
@traceable u7_i29(a) = begin a = sort([a, 0 .* a]; by = sum)[2]; a[1] = 9.0; a[2] end
@traceable u7_i30(a) = begin a = vcat([a], [0 .* a])[1]; a[1] = 9.0; a[2] end
@traceable u7_i31(a) = begin a = view(a, 1:4); u7_nine!(a); a[2] end
@traceable u7_i32(a) = begin a = filter(r -> r[1] > 0, [a])[1]; a[1] = 9.0; a[2] end
one(f, more...) = :(begin v = 2 .* x; y = $f($(more...), v); y + v[1] + 10v[2] end)
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
after = :(rows[1][1] + 10rows[2][1])
names = [Symbol(:i, k) => one(Symbol(:u7_i, k)) for k in 1:32 if !(k in (10, 11))]
bodies = (; names...,
    i10 = one(:u7_i10, :u7_same), i10b = one(:u7_i10, :(q -> q)), i10c = one(:u7_i10, :copy), i11 = one(:u7_i11, :((f = u7_same, c = 1.0))),
    fcall = prog(:(y = u7_call.(u7_nine!, rows)), :(y[1] + 100y[2] + $after)), fcallr = prog(:(y = u7_call.(Ref(u7_nine!), rows)), :(y[1] + 100y[2] + $after)), fcalll = prog(:(y = u7_call.(q -> (q[1] = 9.0; q[2]), rows)), :(y[1] + 100y[2] + $after)),
    mapdot = prog(:(g = [rows, [x .+ 1]]), :(y = map.(u7_nine!, g)), :(y[1][1] + y[2][1] + $after)), sumdot = prog(:(g = [rows, [x .+ 1]]), :(y = sum.(u7_nine!, g)), :(y[1] + y[2] + $after)),
    filt = prog(:(filter!.(q -> q > 0, rows)), :(length(rows[1]) + $after)),
    kwd = prog(:(y = u7_kw!.(rows; c = 5.0)), :(y[1] + 100y[2] + $after)), kwd2 = prog(:(y = u7_kw!.(rows, c = 5.0)), :(y[1] + 100y[2] + $after)), kwd3 = prog(:(y = u7_kw!.(rows)), :(y[1] + 100y[2] + $after)), kwm = prog(:(y = map(r -> u7_kw!(r; c = 5.0), rows)), :(y[1] + 100y[2] + $after)), splatd = prog(:(t = (rows,)), :(y = u7_nine!.(t...)), :(y[1] + 100y[2] + $after)),
    plain = prog(:(y = u7_plain!.(rows)), :(y[1] + 100y[2] + $after)), plain2 = prog(:(y = u7_plain2!.(rows)), :(y[1] + 100y[2] + $after)), plainm = prog(:(y = map(u7_plain!, rows)), :(y[1] + 100y[2] + $after)), plainc = prog(:(y = [u7_plain!(r) for r in rows]), :(y[1] + 100y[2] + $after)), plain1 = :(begin v = 2 .* x; y = u7_plain!(v); y + v[1] end), plaindo = prog(:(y = u7_call.(u7_plain!, rows)), :(y[1] + 100y[2] + $after)),
    applyl = prog(:(y = u7_apply(rr -> sum(u7_nine!.(rr)), rows)), :(y + $after)), applyf = prog(:(g(rr) = sum(u7_nine!.(rr))), :(y = u7_apply(g, rows)), :(y + $after)), localc = prog(:(c = 9.0), :(y = (r -> (r[1] = c; r[2])).(rows)), :(y[1] + 100y[2] + $after)),
    # both kinds that a loop has to own
    both = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; u7_row!(rows); length(rows) < 4 && u7_grow!(rows); end; s + rows[2][1] + length(rows) end),
    both2 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; length(rows) < 4 && u7_grow!(rows); u7_row!(rows); end; s + rows[2][1] + length(rows) end),
    both3 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; rows[2][1] = 7.0; length(rows) < 4 && push!(rows, [5.0, 6.0]); end; s + rows[2][1] + length(rows) end),
    both4 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; u7_row!(rows); length(rows) < 4 && push!(rows, [5.0, 6.0]); end; s + rows[2][1] + length(rows) end),
    both5 = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; rows[2][1] = 7.0; length(rows) < 4 && u7_grow!(rows); end; s + rows[2][1] + length(rows) end),
    both6 = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); push!(rows, 3 .* x); s = 0.0; for r in rows; s = 2s + r[1]; u7_row!(rows); length(rows) < 4 && u7_grow!(rows); end; s + rows[2][1] + length(rows) end),
    bothv = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; u7_last!(v); length(v) < 7 && u7_growv!(v); end; s + length(v) end),
    growf = :(begin v = 2 .* x; s = 0.0; for q in v; s = 2s + q; length(v) < 7 && u7_growv!(v); end; s + length(v) end),
    rowf = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; u7_row!(rows); end; s + rows[2][1] end),
    growrows = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; s = 2s + r[1]; length(rows) < 4 && u7_grow!(rows); end; s + rows[2][1] + length(rows) end),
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

runall(bodies, (:H, :P, :D), :r10u7)
end

error("compare the verdicts with main")
