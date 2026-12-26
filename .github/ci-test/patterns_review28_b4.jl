module R8B4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8k_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable r8k_double(v, c) = begin if c > 0; v = 2 .* v; end; v end
@traceable r8k_double3(v, c, d) = begin if c > d; v = d .* v; end; v end
@traceable r8k_acc!(out, q) = begin out[1] += q; out[1] end
@traceable r8k_swap_view!(v, i, j) = begin v[i], v[j] = v[j], v[i]; v end
@traceable r8k_append_row!(rows, x) = begin push!(rows, 2 .* x); nothing end
@traceable r8k_mean_rows(rows) = begin m = zeros(length(rows[1])); for r in rows; m .+= r; end; m ./ length(rows) end
@traceable r8k_deviation(rows) = begin m = r8k_mean_rows(rows); [r .- m for r in rows] end
bodies = (
    ret_named = :(begin v = copy(x); u = copy(x); w = r8k_double3(v, x[3] - 1, r8k_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    ret_named2 = :(begin v = copy(x); u = copy(x); w = r8k_double3(v, x[3] + 9, r8k_nine!(u)); w[1] = 9.0; v[1] + u[1] end),
    ret_plain = :(begin v = copy(x); w = r8k_double3(v, x[3] - 1, 3.0); w[1] = 9.0; v[1] end),
    ret_call = :(begin v = copy(x); w = r8k_double(v, x[3] * sum(v)); w[1] = 9.0; v[1] end),
    ret_sum = :(begin v = copy(x); s = sum(r8k_double(v, x[3])) + r8k_nine!(v) + sum(r8k_double(v, x[1])); s end),
    # rows that are read again after another took their place
    old_row = :(begin rows = [2 .* x, 3 .* x]; old = rows[1]; rows[1] = 5 .* x; old[2] + rows[1][2] end),
    old_row_owned = :(begin rows = [2 .* x, 3 .* x]; rows[2] = 4 .* x; old = rows[1]; rows[1] = 5 .* x; old[2] + rows[1][2] end),
    old_row_loop = :(begin state = [copy(x), zeros(4)]; for i in 1:3; old = state[1]; state[1] = old .+ state[2]; state[2] = old; end; state[1][2] + 10state[2][2] end),
    old_row_sum = :(begin rows = [2 .* x, 3 .* x]; for i in 1:2; old = rows[i]; rows[i] = 2 .* old; rows[i][1] += old[1]; end; rows[1][1] + 10rows[2][1] end),
    old_row_comp = :(begin rows = [i .* x for i in 1:3]; old = rows[1]; rows[1] = rows[3]; rows[3] = old; rows[1][2] + 10rows[3][2] end),
    old_row_comp_swap = :(begin rows = [i .* x for i in 1:3]; for i in 1:1; rows[1], rows[3] = rows[3], rows[1]; end; rows[1][2] + 10rows[3][2] end),
    old_row_push = :(begin rows = Vector{Float64}[]; for i in 1:3; push!(rows, i .* x); end; old = rows[1]; rows[1] = rows[3]; rows[3] = old; rows[1][2] + 10rows[3][2] end),
    old_row_push_arg = :(begin rows = Vector{Float64}[]; r8k_append_row!(rows, x); r8k_append_row!(rows, 2 .* x); rows[1], rows[2] = rows[2], rows[1]; rows[1][2] + 10rows[2][2] end),
    old_mats = :(begin ms = [ones(2, 2), 2 .* ones(2, 2)]; ms[1] = 3 .* ms[1]; ms[1], ms[2] = ms[2], ms[1]; ms[1][1, 1] + 10ms[2][1, 1] + x[1] end),
    # everyday code with the same forms
    counter = :(begin out = [0.0]; for q in x; r8k_acc!(out, q); end; out[1] end),
    counter2 = :(begin out = [0.0]; s = sum(r8k_acc!(out, q) for q in x); s + out[1] end),
    counter3 = :(begin out = [0.0]; s = 0.0; for q in x; s += r8k_acc!(out, q) * out[1]; end; s end),
    swaps = :(begin v = copy(x); for i in 1:2; r8k_swap_view!(v, i, 5 - i); end; sum(v .* (1:4)) end),
    rows_mean = :(begin rows = [i .* x for i in 1:3]; d = r8k_deviation(rows); sum(d[1]) + 10d[3][2] end),
    rows_mean2 = :(begin rows = Vector{Float64}[]; for i in 1:3; push!(rows, i .* x); end; d = r8k_deviation(rows); push!(rows, d[1]); sum(rows[4]) + length(rows) end),
    rows_filter = :(begin rows = [i .* x for i in 1:3]; keep = [r for r in rows if r[1] > 0.6]; length(keep) + keep[1][2] end),
    rows_closure = :(begin rows = [i .* x for i in 1:3]; dotted(i, j) = sum(rows[i] .* rows[j]); G = [dotted(i, j) for i in 1:3, j in 1:3]; sum(G) + G[1, 2] end),
    rows_update = :(begin rows = [i .* x for i in 1:3]; for i in 2:3; rows[i] = rows[i] .- (sum(rows[i] .* rows[1]) / sum(abs2, rows[1])) .* rows[1]; end; sum(rows[3]) + rows[1][2] end),
    rows_inplace = :(begin rows = [i .* x for i in 1:3]; for i in 1:3, j in 1:4; rows[i][j] = rows[i][j]^2; end; rows[2][2] + rows[3][4] end),
    rows_other = :(begin rows = [i .* x for i in 1:3]; rows[1][2] += sum(rows[2]) + maximum(rows[3]); rows[1][2] end),
    rows_other2 = :(begin rows = [i .* x for i in 1:3]; f(i) = sum(rows[i]); for i in 1:3; rows[i][1] += f(i); end; rows[1][1] + 10rows[3][1] end),
    rows_other3 = :(begin rows = [i .* x for i in 1:3]; k = 0; next!() = begin 1.0 end; rows[2][1] *= next!(); rows[2][1] end),
    nested_fn = :(begin f(a) = begin g(b) = a * b + x[1]; g(2.0) + g(a) end; f(1.5) + f(x[2]) end),
    compose = :(begin h = sqrt ∘ abs; h(x[3]) + sum(h.(x)) end),
    adders = :(begin add(a) = b -> a + b; g = add(x[1]); g(1.0) + add(2.0)(x[2]) end),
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

runall(bodies, (:H, :P, :D), :r8k)
end

error("compare the verdicts with main")
