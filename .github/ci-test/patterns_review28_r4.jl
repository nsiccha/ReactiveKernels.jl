module R12A
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r11_longer!(v, t) = begin push!(v, t); nothing end
@traceable r11_swap!(r) = begin r[1], r[2] = r[2], r[1]; nothing end
@traceable r12_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable r12_own(q) = begin q = copy(q); q[1] = 9.0; sum(q) end
@traceable r12_twice!(q, t) = begin q .*= t; nothing end
@traceable r12_scaled(q, t) = q .* t
bodies = (;
    swap_local = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; rows[1][2] += sw(); rows[1][2] + 10rows[2][2] end),
    swap_deep = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; g() = sw() + 1; rows[1][2] += g(); rows[1][2] + 10rows[2][2] end),
    swap_first = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; t = sw(); rows[1][2] += t; rows[1][2] + 10rows[2][2] end),
    swap_beside = :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; s = rows[1][2] + sw(); s + rows[1][2] + 10rows[2][2] end),
    replace_local = :(begin rows = [2 .* x, 3 .* x]; re() = begin rows[1] = 5 .* x; 7.0 end; rows[1][2] += re(); rows[1][2] + 10rows[2][2] end),
    replace_other = :(begin rows = [2 .* x, 3 .* x]; re() = begin rows[2] = 5 .* x; 7.0 end; rows[1][2] += re(); rows[1][2] + 10rows[2][2] end),
    recursive = :(begin rows = [2 .* x, 3 .* x]; g(n) = n > 2 ? 1.0 : n * 2.0; rows[1][2] += g(1); rows[1][2] + 10rows[2][2] end),
    dot_lambda = :(begin rows = [2 .* x, 3 .* x]; f = q -> begin q[1] = 9.0; sum(q) end; y = f.(rows); rows[1][1] + y[1] + 10y[2] end),
    dot_helper = :(begin rows = [2 .* x, 3 .* x]; y = r12_nine!.(rows); rows[1][1] + y[1] + 10y[2] end),
    dot_own = :(begin rows = [2 .* x, 3 .* x]; y = r12_own.(rows); rows[1][1] + y[1] + 10y[2] end),
    dot_new = :(begin rows = [2 .* x, 3 .* x]; y = r12_nine!.(copy.(rows)); rows[1][1] + y[1] + 10y[2] end),
    dot_new2 = :(begin rows = [2 .* x, 3 .* x]; y = r12_nine!.([copy(r) for r in rows]); rows[1][1] + y[1] + 10y[2] end),
    dot_numbers = :(begin rows = [2 .* x, 3 .* x]; r12_twice!.(rows, 2.0); rows[1][1] + 10rows[2][2] end),
    dot_two = :(begin rows = [2 .* x, 3 .* x]; r12_twice!.(rows, [2.0, 3.0]); rows[1][1] + 10rows[2][2] end),
    dot_pure_two = :(begin rows = [2 .* x, 3 .* x]; y = r12_scaled.(rows, [2.0, 3.0]); y[1][1] + 10y[2][2] end),
    dot_sort = :(begin rows = [2 .* x, 3 .* x]; sort!.(rows); rows[1][1] + 10rows[2][2] end),
    dot_sorted = :(begin rows = [2 .* x, 3 .* x]; y = sort.(rows); rows[1][1] + 10y[2][2] end),
    dot_fill = :(begin rows = [2 .* x, 3 .* x]; fill!.(rows, 4.0); rows[1][1] + 10rows[2][2] end),
    dot_reverse = :(begin rows = [2 .* x, 3 .* x]; reverse!.(rows); rows[1][1] + 10rows[2][2] end),
    dot_push = :(begin rows = [copy(x), 3 .* x]; push!.(rows, 4.0); length(rows[1]) + 10rows[2][2] end),
    dot_store = :(begin rows = [2 .* x, 3 .* x]; rows[1] .= rows[2] .+ 1; rows[1][1] + 10rows[2][2] end),
    dot_first = :(begin rows = [2 .* x, 3 .* x]; y = first.(rows) .+ last.(rows); y[1] + 10y[2] end),
    dot_index = :(begin rows = [2 .* x, 3 .* x]; y = getindex.(rows, 2); y[1] + 10y[2] end),
    dot_index2 = :(begin rows = [2 .* x, 3 .* x]; y = getindex.(rows, [1, 2]); y[1] + 10y[2] end),
    dot_identity = :(begin rows = [2 .* x, 3 .* x]; y = identity.(rows); y[1][1] = 9.0; rows[1][1] + 10y[2][2] end),
    dot_identity2 = :(begin rows = [2 .* x, 3 .* x]; y = (q -> q).(rows); rows[1][1] = 9.0; y[1][1] + 10y[2][2] end),
    map_lambda = :(begin rows = [2 .* x, 3 .* x]; y = map(q -> begin q[1] = 9.0; sum(q) end, rows); rows[1][1] + y[1] + 10y[2] end),
    dot_nested = :(begin rows = [[x, 2 .* x], [3 .* x]]; y = length.(rows); y[1] + 10y[2] end),
    dot_scalar_c = :(begin rows = [2 .* x, 3 .* x]; c = [1.0]; f = q -> c[1] * sum(q); y = f.(rows); c[1] = 5.0; z = f.(rows); y[1] + 10z[2] end),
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

runall(bodies, (:H, :P, :D), :r12a)
end

error("compare the verdicts with main")
