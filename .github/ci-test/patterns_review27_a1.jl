module R7A1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r7a_store_with(f, q) = begin q[1][2] += f(1.0); q[1][2] end
@traceable r7a_two(f, q, x) = begin q[2][1] += f(q, 2); 10q[2][1] + q[1][1] end
@traceable r7a_put!(q, i, a) = begin q[i] = a; 7.0 end
@traceable r7a_put_deep!(q, i, a) = r7a_put!(q, i, a)
@traceable r7a_put_or!(q, i, a) = begin if i == 1; q[i] = a; else; q[2] = 3 .* a; end; 7.0 end
@traceable r7a_put_alias!(q, a) = begin z = q; z[1] = a; 7.0 end
@traceable r7a_put_tuple!(t, a) = begin t[1][1] = a; 7.0 end
@traceable r7a_put_loop!(q, a) = begin for i in eachindex(q); q[i] = i .* a; end; 7.0 end
@traceable r7a_rec!(q, i, a) = begin i == 0 && return 7.0; q[i] = i .* a; r7a_rec!(q, i - 1, a) end
bodies = (
    shadow_param = :(begin i = 1; rows = [2 .* x, 3 .* x]; sw = i -> begin rows[i] = 5 .* x; 7.0 end; rows[2][1] += sw(2); 10rows[2][1] + rows[1][1] end),
    shadow_named = :(begin i = 1; rows = [2 .* x, 3 .* x]; sw(i) = begin rows[i] = 5 .* x; 7.0 end; rows[2][1] += sw(i + 1); 10rows[2][1] + rows[1][1] end),
    shadow_loop = :(begin i = 1; rows = [2 .* x, 3 .* x]; rows[2][1] += (begin for i in 2:2; rows[i] = 5 .* x; end; 7.0 end); 10rows[2][1] + rows[1][1] end),
    shadow_gen = :(begin i = 1; rows = [2 .* x, 3 .* x]; rows[2][1] += sum([(rows[i] = 5 .* x; 7.0) for i in 2:2]); 10rows[2][1] + rows[1][1] end),
    shadow_let = :(begin i = 1; rows = [2 .* x, 3 .* x]; rows[2][1] += (let i = 2; rows[i] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    shadow_do = :(begin i = 1; rows = [2 .* x, 3 .* x]; rows[2][1] += sum(map(2:2) do i; rows[i] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    counter = :(begin i = 1; rows = [2 .* x, 3 .* x]; rows[2][1] += (begin i += 1; rows[i] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    name_index = :(begin i = 2; rows = [2 .* x, 3 .* x]; rows[i][1] += (begin rows[2] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    name_index2 = :(begin i = 2; j = 2; rows = [2 .* x, 3 .* x]; rows[i][1] += (begin rows[j] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    end_index = :(begin rows = [2 .* x, 3 .* x]; rows[end][1] += (begin rows[2] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    end_target = :(begin rows = [2 .* x, 3 .* x]; rows[2][1] += (begin rows[end] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] end),
    old_seen = :(begin rows = [2 .* x, 3 .* x]; old = rows[2]; rows[2][1] += (begin rows[end] = 5 .* x; 7.0 end); 10rows[2][1] + rows[1][1] + 100old[1] end),
    captured_given = :(begin rows = [2 .* x, 3 .* x]; f = t -> begin rows[1] = 5 .* x; 7.0 end; r7a_store_with(f, rows) + 10rows[1][2] end),
    given_pair = :(begin rows = [2 .* x, 3 .* x]; r7a_two((r, i) -> begin r[i] = 5 .* x; 7.0 end, rows, x) end),
    given_put = :(begin rows = [2 .* x, 3 .* x]; r7a_two((r, i) -> r7a_put!(r, i, 5 .* x), rows, x) end),
    setindex = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin setindex!(rows, 5 .* x, 1); 7.0 end); rows[1][2] + 10rows[2][2] end),
    fill_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin fill!(rows, 5 .* x); 7.0 end); rows[1][2] + 10rows[2][2] end),
    copyto_rows = :(begin rows = [2 .* x, 3 .* x]; other = [5 .* x, 6 .* x]; rows[1][2] += (begin copyto!(rows, other); 7.0 end); rows[1][2] + 10rows[2][2] + 100other[1][2] end),
    dotted_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin rows .= [5 .* x, 6 .* x]; 7.0 end); rows[1][2] + 10rows[2][2] end),
    slice_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin rows[1:2] = [5 .* x, 6 .* x]; 7.0 end); rows[1][2] + 10rows[2][2] end),
    swap_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin (rows[1], rows[2]) = (rows[2], rows[1]); 7.0 end); rows[1][2] + 10rows[2][2] end),
    sort_rows = :(begin rows = [3 .* x, 2 .* x]; rows[1][2] += (begin sort!(rows; by = first); 7.0 end); rows[1][2] + 10rows[2][2] end),
    insert_rows = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin insert!(rows, 1, 5 .* x); 7.0 end); rows[1][2] + 10rows[2][2] end),
    deleteat_rows = :(begin rows = [2 .* x, 3 .* x, 4 .* x]; rows[1][2] += (begin deleteat!(rows, 1); 7.0 end); rows[1][2] + 10rows[2][2] end),
    record_rows = :(begin rows = [2 .* x, 3 .* x]; r = (; rows, n = 1); r.rows[1][2] += (begin r.rows[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    record_rows2 = :(begin rows = [2 .* x, 3 .* x]; r = (; rows, n = 1); rows[1][2] += (begin r.rows[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    record_rows3 = :(begin rows = [2 .* x, 3 .* x]; r = (; rows, n = 1); old = rows[1]; rows[1][2] += (begin r.rows[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] + 100old[2] end),
    tuple_rows = :(begin rows = [2 .* x, 3 .* x]; t = (rows, 1); rows[1][2] += (begin t[1][1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    split_alias = :(begin rows = [2 .* x, 3 .* x]; (other, n) = (rows, 1); rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    ternary_alias = :(begin rows = [2 .* x, 3 .* x]; other = x[1] > 0 ? rows : [x, x]; rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    identity_alias = :(begin rows = [2 .* x, 3 .* x]; other = identity(rows); rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    block_alias = :(begin rows = [2 .* x, 3 .* x]; other = (begin rows end); rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    for_alias = :(begin rows = [2 .* x, 3 .* x]; for other in (rows,); rows[1][2] += (begin other[1] = 5 .* x; 7.0 end); end; rows[1][2] + 10rows[2][2] end),
    let_alias = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (let r = rows; r[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    view_alias = :(begin rows = [2 .* x, 3 .* x]; w = view(rows, 1:1); rows[1][2] += (begin w[1] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][2] end),
    two_helpers = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r7a_put_deep!(rows, 1, 5 .* x); rows[1][2] + 10rows[2][2] end),
    helper_or = :(begin rows = [2 .* x, 3 .* x]; rows[2][2] += r7a_put_or!(rows, 2, 5 .* x); rows[1][2] + 10rows[2][2] end),
    helper_alias = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r7a_put_alias!(rows, 5 .* x); rows[1][2] + 10rows[2][2] end),
    helper_tuple = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += r7a_put_tuple!((rows, 1), 5 .* x); rows[1][2] + 10rows[2][2] end),
    helper_loop = :(begin rows = [2 .* x, 3 .* x]; rows[2][2] += r7a_put_loop!(rows, 5 .* x); rows[1][2] + 10rows[2][2] end),
    helper_rec = :(begin rows = [2 .* x, 3 .* x]; rows[2][2] += r7a_rec!(rows, 2, 5 .* x); rows[1][2] + 10rows[2][2] end),
    pipe = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (rows |> r -> r7a_put!(r, 1, 5 .* x)); rows[1][2] + 10rows[2][2] end),
    deep3 = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; g[1][2][1] += (begin g[1] = [5 .* x, 6 .* x]; 7.0 end); g[1][2][1] end),
    deep3b = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; in1 = g[1]; g[1][2][1] += (begin in1[2] = 5 .* x; 7.0 end); g[1][2][1] end),
    deep3c = :(begin g = [[2 .* x, 3 .* x], [4 .* x]]; old = g[1][2]; g[1][2][1] += (begin g[1][2] = 5 .* x; 7.0 end); g[1][2][1] + 10old[1] end),
    matrix_row = :(begin rows = [[x[1] x[2]; x[3] x[4]], ones(2, 2)]; rows[1][1, 2] += (begin rows[1] = zeros(2, 2); 7.0 end); rows[1][1, 2] + 10rows[2][1, 2] end),
    dict_of_vec = :(begin d = Dict("a" => 2 .* x, "b" => 3 .* x); d["a"][2] += (begin d["a"] = 5 .* x; 7.0 end); d["a"][2] + 10d["b"][2] end),
    dict_sym = :(begin d = Dict(:a => 2 .* x, :b => 3 .* x); d[:a][2] += (begin d[:a] = 5 .* x; 7.0 end); d[:a][2] + 10d[:b][2] end),
    plain_end = :(begin rows = [2 .* x, 3 .* x]; old = rows[2]; rows[2][end] = (begin rows[2] = 5 .* x; 7.0 end); rows[2][4] + 10old[4] end),
    branch_in = :(begin rows = [2 .* x, 3 .* x]; for k in 1:2; rows[k][1] += (k == 2 ? (begin rows[k] = 5 .* x; 7.0 end) : 1.0); end; rows[1][1] + 10rows[2][1] end),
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

runall(bodies, (:H, :P, :D), :r7a)
end

error("compare the verdicts with main")
