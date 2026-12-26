module R8B1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r8g_swap!(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable r8g_swap_plain!(r) = begin r[1], r[2] = r[2], r[1]; nothing end
@traceable r8g_swap_temp!(r) = begin t = r[1]; r[1] = r[2]; r[2] = t; nothing end
@traceable r8g_sum(v) = begin s = 0.0; for q in v; s += q; end; s end
bodies = (
    swap_alone = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; a = sw(); a + rows[1][2] + 10rows[2][2] end),
    swap_arrow = :(begin rows = [2 .* x, 3 .* x]; sw = () -> begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; a = sw(); a + rows[1][2] + 10rows[2][2] end),
    swap_local = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; rows[1][2] += sw(); rows[1][2] + 10rows[2][2] end),
    swap_local_temp = :(begin rows = [2 .* x, 3 .* x]; sw() = begin t = rows[1]; rows[1] = rows[2]; rows[2] = t; 7.0 end; rows[1][2] += sw(); rows[1][2] + 10rows[2][2] end),
    swap_local_ij = :(begin rows = [2 .* x, 3 .* x]; sw(i, j) = begin rows[i], rows[j] = rows[j], rows[i]; 7.0 end; rows[1][2] += sw(1, 2); rows[1][2] + 10rows[2][2] end),
    swap_param = :(begin rows = [2 .* x, 3 .* x]; sw(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end; rows[1][2] += sw(rows); rows[1][2] + 10rows[2][2] end),
    move_local = :(begin rows = [2 .* x, 3 .* x]; mv() = begin rows[2] = rows[1]; 7.0 end; rows[1][2] += mv(); rows[1][2] + 10rows[2][2] end),
    move_put = :(begin rows = [2 .* x, 3 .* x]; mv() = begin rows[2] = rows[1]; rows[1] = 5 .* x; 7.0 end; rows[1][2] += mv(); rows[1][2] + 10rows[2][2] end),
    move_let = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (let r = rows; r[1], r[2] = r[2], r[1]; 7.0 end); rows[1][2] + 10rows[2][2] end),
    swap_helper = :(begin rows = [2 .* x, 3 .* x]; r8g_swap_plain!(rows); rows[1][2] + 10rows[2][2] end),
    swap_helper_t = :(begin rows = [2 .* x, 3 .* x]; r8g_swap_temp!(rows); rows[1][2] + 10rows[2][2] end),
    swap_then = :(begin rows = [2 .* x, 3 .* x]; r8g_swap_plain!(rows); rows[1][2] = 7.0; rows[1][2] + 10rows[2][2] end),
    shorter = :(begin rows = [2 .* x, 3 .* x]; rows[1] = x[1:2]; sum(rows[1]) + sum(rows[2]) end),
    shorter_list = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); rows[1] = x[1:2]; sum(rows[1]) end),
    let_push = :(begin v = Float64[]; push!(v, x[1]); let v = v; push!(v, 2.0); end; sum(v) + length(v) end),
    let_push_w = :(begin v = Float64[]; push!(v, x[1]); let w = v; push!(w, 2.0); end; sum(v) + length(v) end),
    let_push_copy = :(begin v = copy(x); let v = v; push!(v, 2.0); end; sum(v) + length(v) end),
    let_push_in = :(begin v = Float64[]; push!(v, x[1]); a = let v = v; push!(v, 2.0); sum(v); end; a + 10sum(v) + length(v) end),
    let_push_loop = :(begin v = Float64[]; for q in x; let q = 2q, v = v; push!(v, q); end; end; sum(v) + length(v) end),
    let_push_after = :(begin v = Float64[]; push!(v, x[1]); let v = v; push!(v, 2.0); end; push!(v, 3.0); sum(v) + length(v) end),
    let_append = :(begin v = Float64[]; push!(v, x[1]); let v = v; append!(v, x); end; sum(v) + length(v) end),
    let_sort = :(begin v = Float64[]; for q in x; push!(v, q); end; let v = v; sort!(v); end; v[1] end),
    let_store = :(begin v = Float64[]; push!(v, x[1]); let v = v; v[1] = 9.0; end; v[1] end),
    let_store_w = :(begin v = Float64[]; push!(v, x[1]); let w = v; w[1] = 9.0; end; v[1] end),
    name_push = :(begin v = Float64[]; push!(v, x[1]); w = v; push!(w, 2.0); sum(v) + length(v) end),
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

runall(bodies, (:H, :P), :r8g)
for n in (:H_swap_alone, :H_swap_local, :H_let_push, :H_let_store)
    k = getfield(@__MODULE__, Symbol(:kr8gf_, n))
    try; src = jax_source(k; have = (:s, :x), want = :total, data = (:x,)); println("TEXT ", n); at = findfirst("def _rk_r8g", src); at2 = findfirst("def prepare_data", src); println(first(src[first(something(at, at2)):end], 1500)); catch e; println("TEXT ", n, " refused"); end
end
end

error("compare the verdicts with main")
