module R8A2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8b_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8b_first_row!(g, a) = begin first(g)[1] = a; 7.0 end
@traceable r8b_in_copy!(g, a) = begin t = copy(g); t[1][1] = a; 7.0 end
@traceable r8b_in_shallow!(g, a) = begin t = copy(g); t[1] = [a, a]; 7.0 end
@traceable r8b_swap!(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable r8b_put!(r, i, a) = begin r[i] = a; 7.0 end
@traceable r8b_row(r, i) = r[i]
@traceable r8b_grow!(a, q) = begin push!(a, q); length(a) end
bodies = (
    # the outer entry reached by a reader, two levels deep
    first_store = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin first(g)[1] = 5 .* x; 7.0 end); g[1][1][2] end),
    first_named = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin t = first(g); t[1] = 5 .* x; 7.0 end); g[1][1][2] end),
    last_named = :(begin g = [[4 .* x], [2 .* x, 3 .* x]]; t = last(g); g[2][1][2] += (begin t[1] = 5 .* x; 7.0 end); g[2][1][2] end),
    copy_deep = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin t = copy(g); t[1][1] = 5 .* x; 7.0 end); g[1][1][2] end),
    reverse_deep = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin t = reverse(g); t[2][1] = 5 .* x; 7.0 end); g[1][1][2] end),
    collect_deep = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin t = collect(g); t[1][1] = 5 .* x; 7.0 end); g[1][1][2] end),
    helper_first = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += r8b_first_row!(g, 5 .* x); g[1][1][2] end),
    helper_copy = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += r8b_in_copy!(g, 5 .* x); g[1][1][2] end),
    helper_shallow = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += r8b_in_shallow!(g, 5 .* x); g[1][1][2] end),
    getindex_deep = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin getindex(g, 1)[1] = 5 .* x; 7.0 end); g[1][1][2] end),
    helper_row_deep = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][1][2] += (begin r8b_row(g, 1)[1] = 5 .* x; 7.0 end); g[1][1][2] end),
    # swapped by a function, a loop, a closure
    swap_helper = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r8b_swap!(rows); rows[1][2] + 10rows[2][2] end),
    swap_local = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; rows[1][2] += sw(); rows[1][2] + 10rows[2][2] end),
    swap_temp = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin t = rows[1]; rows[1] = rows[2]; rows[2] = t; 7.0 end); rows[1][2] + 10rows[2][2] end),
    reverse_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin reverse!(rows); 7.0 end); rows[1][2] + 10rows[2][2] end),
    pop_row = :(begin rows = [2 .* x, 3 .* x]; old = rows[2]; rows[2][2] += length(pop!(rows)); old[2] + length(rows) end),
    put_getter = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r8b_put!(rows, 1, r8b_row(rows, 2)); rows[1][2] + 10rows[2][2] end),
    in_while = :(begin rows = [2 .* x, 3 .* x]; k = 0; while k < 2; k += 1; rows[k][1] += (begin rows[k] = k .* x; 1.0 end); end; rows[1][1] + 10rows[2][1] end),
    in_branch = :(begin rows = [2 .* x, 3 .* x]; if x[1] > 0; rows[1][1] += (begin x[2] > 1 && (rows[1] = 4 .* x); 1.0 end); end; rows[1][1] + 10rows[2][1] end),
    dict_row = :(begin d = Dict(:a => 2 .* x, :b => 3 .* x); d[:a][2] += (begin d[:a] = 5 .* x; 7.0 end); d[:a][2] + 10d[:b][2] end),
    dict_get = :(begin d = Dict(1 => 2 .* x); d[1][2] += (begin get!(d, 2, 5 .* x)[1] = 3.0; 7.0 end); d[1][2] + 10d[2][1] end),
    ends = :(begin rows = [2 .* x, 3 .* x]; rows[1][end] = (begin rows[1] = x[1:2]; 7.0 end); sum(rows[1]) end),
    end_min1 = :(begin rows = [2 .* x, 3 .* x]; rows[1][end-1] *= (begin rows[1] = x[1:2]; 7.0 end); sum(rows[1]) end),
    pushed_beside = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r8b_grow!(rows, 4 .* x); rows[1][2] + length(rows) end),
    pushed_after = :(begin rows = [2 .* x, 3 .* x]; r = rows[1]; rows[1][2] += r8b_grow!(rows, 4 .* x); r[2] + length(rows) end),
    slots = :(begin rows = [2 .* x, 3 .* x]; for i in 1:2; rows[i][i] += (begin rows[3-i] = i .* x; sum(rows[i]) end); end; rows[1][1] + 10rows[2][2] end),
    # closures that rebind, called beside what they rebind
    rebinds = :(begin n = 2.0; f = () -> (n = 3.0; 1.0); a = n * f() + n; a end),
    rebinds_arg = :(begin v = copy(x); f() = (v = 5 .* x; 1.0); a = v[1] + f() + v[1]; a end),
    rebinds_dot = :(begin v = copy(x); u = v; f() = (v = 5 .* x; 7.0); v .= f(); u[1] + 10v[1] end),
    rebinds_index = :(begin i = 1; v = copy(x); f() = (i = 2; 7.0); v[i] += f(); v[1] + 10v[2] end),
    rebinds_row = :(begin rows = [2 .* x, 3 .* x]; f() = (rows = [x, x]; 7.0); o = rows; rows[1][2] += f(); o[1][2] + 10rows[1][2] end),
    # names that a scope hides
    let_hides = :(begin v = copy(x); v[1] = (let v = 3 .* x; v[2] = 1.0; sum(v) end); v[1] + v[2] end),
    let_twice = :(begin v = copy(x); let v = v, w = v; w[1] = 5.0; end; v[1] end),
    let_nested = :(begin v = copy(x); let v = v; let v = v; v[1] = 5.0; end; end; v[1] end),
    let_nested2 = :(begin v = copy(x); let v = v; let v = 2 .* v; v[1] = 5.0; end; v[2] = 8.0; end; v[1] + v[2] end),
    let_own = :(begin v = copy(x); a = let v = v; v = 2 .* v; v[1] = 9.0; sum(v) end; a + v[1] end),
    let_helper = :(begin v = copy(x); a = let w = v; r8b_nine!(w) end; a + v[1] end),
    let_closure = :(begin v = copy(x); f = let v = v; t -> v[1] * t end; v[1] = 5.0; f(2.0) end),
    let_fn = :(begin v = copy(x); f = t -> r8b_nine!(v) * t; a = let v = 2 .* x; f(2.0) + v[1] end; a + v[1] end),
    let_rows = :(begin rows = [2 .* x, 3 .* x]; let rows = rows; rows[1][1] = 9.0; end; rows[1][1] end),
    let_list = :(begin v = Float64[]; push!(v, x[1]); let v = v; push!(v, 2.0); end; sum(v) + length(v) end),
    let_loop = :(begin v = copy(x); for i in 1:3; let v = v, i = i; v[i] += i; end; end; sum(v .* (1:4)) end),
    let_ifs = :(begin v = copy(x); let v = v; if x[1] > 0; v[1] = 5.0; else; v = 2 .* v; v[2] = 5.0; end; end; v[1] + v[2] end),
    for_hides = :(begin v = copy(x); v[2] += (begin s = 0.0; for v in x; s += v; end; s end); v[2] + v[1] end),
    gen_hides = :(begin v = copy(x); v[2:3] .= maximum(v^2 for v in x); v[2] + v[1] end),
    arg_hides = :(begin v = copy(x); v .+= sum(map(v -> 2v, x)); v[2] + v[1] end),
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

runall(bodies, (:H, :P, :D), :r8b)
end

error("compare the verdicts with main")
