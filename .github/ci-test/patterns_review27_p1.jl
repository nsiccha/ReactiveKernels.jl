module R8P1
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8_nine(a) = begin a[1] = 9.0; a[2] end
@traceable r8_grow!(a) = begin push!(a, 3.0); length(a) end
@traceable r8_use(f, t) = f(t) + 1.0
@traceable r8_rows(rows) = rows[1][2] + length(rows) + sum(rows[end])
bodies = (
    let_write = :(begin v = copy(x); let v = v; v[1] = 9.0; end; v[1] + v[2] end),
    let_write_copy = :(begin v = copy(x); u = let v = copy(v); v[1] = 9.0; sum(v); end; v[1] + u end),
    let_grow_copy = :(begin v = copy(x); u = let v = copy(v); push!(v, 9.0); sum(v); end; length(v) + u end),
    let_grow_fresh = :(begin v = copy(x); u = let v = 2 .* v; push!(v, 9.0); sum(v); end; length(v) + u end),
    let_grow_same = :(begin v = copy(x); u = let v = v; push!(v, 9.0); sum(v); end; length(v) + u end),
    let_grow_other = :(begin v = copy(x); u = let w = v; push!(w, 9.0); sum(w); end; length(v) + u end),
    let_grow_outer = :(begin v = copy(x); u = let w = 2.0; push!(v, w); sum(v); end; length(v) + u end),
    let_helper_grow = :(begin v = copy(x); u = let v = v; r8_grow!(v); end; length(v) + u end),
    let_rows = :(begin rows = [2 .* x, 3 .* x]; let rows = rows; push!(rows, 4 .* x); end; length(rows) + rows[1][1] end),
    list_first = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> sum(rows[1] .* t) + length(rows); f(2.0) end),
    list_ragged = :(begin rows = [2 .* x, [1.0]]; push!(rows, 4 .* x); f = t -> sum(rows[1] .* t) + length(rows) + sum(length(r) for r in rows); f(2.0) end),
    list_given = :(begin rows = [2 .* x, 3 .* x]; f = t -> sum(rows[1] .* t) + length(rows); push!(rows, 4 .* x); r8_use(f, 2.0) end),
    list_given2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); r8_use(t -> sum(rows[1] .* t) + length(rows), 2.0) end),
    list_map = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); sum(map(t -> sum(rows[2] .* t), x)) end),
    list_helper = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); r8_rows(rows) end),
    list_helper_ragged = :(begin rows = [2 .* x, [3.0]]; push!(rows, [1.0, 2.0]); r8_rows(rows) end),
    list_sum = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); u = sum(rows); u[2] end),
    list_reduce = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); u = reduce(vcat, rows); sum(u) + length(u) end),
    list_hcat = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); u = reduce(hcat, rows); u[2, 3] + size(u, 1) end),
    list_comp = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); sum([sum(exp.(r)) for r in rows]) end),
    list_dot = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); sum(sum.(rows)) + sum(length.(rows)) end),
    list_alias = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); q = rows; q[1][1] + q[3][2] end),
    list_write = :(begin rows = [2 .* x, 3 .* x]; f = t -> rows[1][1] * t; push!(rows, 4 .* x); rows[1][1] = 9.0; f(2.0) end),
    list_write_after = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> rows[1][1] * t; rows[1][1] = 9.0; f(2.0) + rows[1][2] end),
    list_write_inside = :(begin rows = [2 .* x, 3 .* x]; f = t -> begin rows[1][1] = 9.0 * t; rows[1][2]; end; push!(rows, 4 .* x); f(2.0) + rows[1][1] end),
    list_write_inside2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> r8_nine(rows[1]) * t; f(2.0) + rows[1][1] end),
    cap_nine = :(begin v = copy(x); f = t -> r8_nine(v) * t; push!(v, 1.0); f(2.0) + 10v[1] end),
    cap_nine2 = :(begin v = copy(x); push!(v, 1.0); f = t -> r8_nine(v) * t; f(2.0) + 10v[1] end),
    cap_nine3 = :(begin v = copy(x); f = t -> r8_nine(v) * t; f(2.0) + 10v[1] end),
    cap_grow = :(begin v = copy(x); f = t -> r8_grow!(v) + t; push!(v, 1.0); f(1.0) + 100length(v) end),
    cap_grow2 = :(begin v = copy(x); f = t -> r8_grow!(v) + t; f(1.0) + 100length(v) end),
    cap_push = :(begin v = copy(x); f = t -> push!(v, t); f(1.0); f(2.0); sum(v) + 100length(v) end),
    cap_push_then = :(begin v = copy(x); f = t -> push!(v, t); push!(v, 7.0); f(2.0); sum(v) + 100length(v) end),
    cap_given_grow = :(begin v = copy(x); push!(v, 7.0); r8_use(t -> r8_grow!(v) * t, 2.0) + 100length(v) end),
    cap_mats = :(begin ms = [ones(2, 2), 2 .* ones(2, 2)]; push!(ms, 3 .* ones(2, 2)); f = t -> sum(ms[3] * [t, x[1]]) + size(ms[1], 1); f(2.0) end),
    cap_nested = :(begin rows = [[[1.0, 2.0], [3.0]], [[4.0]]]; push!(rows, [[5.0, 6.0]]); f = t -> rows[1][1][2] * t + length(rows[3][1]) + length(rows[1]); f(x[2]) end),
    cap_names = :(begin names = ["a", "bb"]; push!(names, "ccc"); f = t -> length(names[3]) * t; f(x[2]) end),
    cap_empty = :(begin rows = V[]; f = t -> length(rows) * t; push!(rows, 4 .* x); f(2.0) + sum(rows[1]) end),
    cap_empty2 = :(begin rows = V[]; f = t -> length(rows) * t; f(2.0) + 1.0 end),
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

runall(bodies, (:H, :P), :r8a)
end

error("compare the verdicts with main")
