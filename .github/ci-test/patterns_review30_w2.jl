module R12w2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable w2_call(f, t) = f(t)
@traceable w2_run(f) = f()
@traceable w2_first(g, k) = g[k][1]
@traceable w2_nine!(a) = begin a[1] = 9.0; nothing end
@traceable w2_total(rows) = begin s = 0.0; for r in rows; s = 2s + sum(r); end; s end
bodies = (
    # nested lists, read as a value
    nested = :(begin rows = [[2 .* x, x[1:2]], [3 .* x]]; push!(rows, [4 .* x]); f = t -> rows[1][1][2] * t + length(rows[3][1]) + length(rows[1]); f(x[2]) end),
    nested_given = :(begin rows = [[2 .* x, x[1:2]], [3 .* x]]; push!(rows, [4 .* x]); f = t -> rows[1][1][2] * t + length(rows[1]); w2_call(f, x[2]) end),
    nested_same = :(begin rows = [[2 .* x, 3 .* x], [4 .* x, 5 .* x]]; push!(rows, [6 .* x, 7 .* x]); f = t -> rows[3][2][2] * t + length(rows); f(x[2]) end),
    nested_three = :(begin g = [[[2 .* x], [3 .* x, x]], [[x]]]; push!(g, [[5 .* x]]); f = t -> g[1][2][1][2] * t + length(g[1]); f(2.0) end),
    nested_empty = :(begin g = Vector{Vector{Float64}}[]; push!(g, Vector{Float64}[]); push!(g, [2 .* x]); f = t -> length(g[1]) + t * g[2][1][2]; f(2.0) end),
    nested_ints = :(begin g = [[[1, 2], [3]], [[4]]]; push!(g, [[5, 6]]); f = t -> g[3][1][2] * t + length(g[1]); f(x[2]) end),
    # a function returns the list; the caller writes into its rows
    back_write = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_write2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); rows[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_run = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); r = w2_run(() -> rows); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_run2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); r = w2_run(() -> rows); rows[2][1] = 9.0; 10rows[2][1] + r[2][1] end),
    back_ragged = :(begin rows = [2 .* x, x[1:2]]; push!(rows, 4 .* x); f = () -> rows; r = f(); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_ragged2 = :(begin rows = [2 .* x, x[1:2]]; push!(rows, 4 .* x); r = w2_run(() -> rows); rows[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_row = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; e = f()[1]; e[1] = 9.0; 10rows[1][1] + e[1] end),
    back_row2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; e = f()[1]; rows[1][1] = 9.0; 10rows[1][1] + e[1] end),
    back_read = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); w2_total(r) + r[3][2] end),
    back_read2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; rows[1][1] = 9.0; r = f(); w2_total(r) + r[1][1] end),
    back_put = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; f()[1][1] = 9.0; 10rows[1][1] end),
    back_put_row = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); r[2] = 5 .* x; 10rows[2][1] + r[2][1] end),
    back_grow = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; push!(f(), 5 .* x); length(rows) + rows[end][2] end),
    back_grow2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); push!(r, 5 .* x); length(rows) + rows[end][2] end),
    back_held = :(begin r1 = 2 .* x; rows = [r1, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); r1[1] = 9.0; 10rows[1][1] + r[1][1] end),
    back_held2 = :(begin r1 = 2 .* x; rows = [r1, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = f(); r[1][1] = 9.0; 10r1[1] + r[1][1] end),
    back_helper = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; w2_nine!(f()[2]); 10rows[2][1] end),
    back_loop = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; for r in f(); r[1] = 9.0; end; w2_total(rows) end),
    # a function that captured the list and writes, or reads after a write
    seen = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> rows[1][1] * t; rows[1][1] = 9.0; f(2.0) end),
    seen2 = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> rows[1][1] * t; a = f(2.0); rows[1][1] = 9.0; a + 10f(2.0) end),
    seen_given = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> rows[1][1] * t; a = w2_call(f, 2.0); rows[1][1] = 9.0; a + 10w2_call(f, 2.0) end),
    seen_grown = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> sum(rows[end]) * t; a = w2_call(f, 2.0); push!(rows, 5 .* x); a + 10w2_call(f, 2.0) end),
    writes = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> begin rows[1][1] = t; nothing end; f(9.0); rows[1][1] end),
    writes_given = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> begin rows[1][1] = t; nothing end; w2_call(f, 9.0); rows[1][1] end),
    writes_nested = :(begin rows = [[2 .* x, x[1:2]], [3 .* x]]; push!(rows, [4 .* x]); f = t -> begin rows[1][1][1] = t; nothing end; f(9.0); rows[1][1][1] end),
    nested_back = :(begin rows = [[2 .* x, x[1:2]], [3 .* x]]; push!(rows, [4 .* x]); f = () -> rows; r = f(); r[1][1][1] = 9.0; 10rows[1][1][1] + r[1][1][1] end),
    nested_back2 = :(begin rows = [[2 .* x, 3 .* x], [3 .* x, x]]; push!(rows, [4 .* x, x]); f = () -> rows; r = f(); rows[1][1][1] = 9.0; 10rows[1][1][1] + r[1][1][1] end),
    # reads that take a list as one value
    stacked = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); m = reduce(hcat, rows); m[1, 1] = 9.0; 10rows[1][1] + sum(m) end),
    copied = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = deepcopy(f()); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    shallow = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = copy(f()); r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    branch = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> rows; r = x[1] > 0 ? f() : rows; r[1][1] = 9.0; 10rows[1][1] + r[1][1] end),
    record = :(begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = () -> (a = rows, b = 1); r = f(); r.a[1][1] = 9.0; 10rows[1][1] + r.a[1][1] end),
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

runall(bodies, (:H, :P), :r12w2)
end

error("compare the verdicts with main")
