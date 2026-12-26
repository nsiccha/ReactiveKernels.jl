module R11s4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable s4_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable s4_all!(rows) = begin s4_nine!.(rows); nothing end
@traceable s4_all_sum!(rows) = sum(s4_nine!.(rows))
@traceable s4_map!(rows) = begin y = [s4_nine!(q) for q in rows]; sum(y) end
@traceable s4_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable s4_devs(rows) = sum(s4_dev.(rows))
two = :(rows = [2 .* x, 3 .* x]); after = :(rows[1][1] + 10rows[2][1])
prog(parts...) = Expr(:block, two, parts...)
bodies = (
    only = prog(:(y = s4_nine!.(rows)), :(y[1] + $after)),
    inhelper = prog(:(s4_all!(rows)), after), inhelper2 = prog(:(y = s4_all_sum!(rows)), :(y + $after)), inhelper3 = prog(:(y = s4_map!(rows)), :(y + $after)),
    helpernew = prog(:(y = s4_all_sum!([2 .* x, 3 .* x])), :(y + $after)),
    helperdev = prog(:(y = s4_devs(rows)), :(y + $after)),
    inlocal = prog(:(g(r) = sum(s4_nine!.(r))), :(y = g(rows)), :(y + $after)),
    inlocal0 = prog(:(g() = sum(s4_nine!.(rows))), :(y = g()), :(y + $after)),
    inlambda = prog(:(y = map(r -> sum(s4_nine!.(r)), [rows])), :(y[1] + $after)),
    inif = prog(:(if x[1] > 0; s4_nine!.(rows); end), after), inloop = prog(:(for k in 1:2; s4_nine!.(rows); end), after),
    inexpr = prog(:(sum(s4_nine!.(rows)) + $after)), inexpr2 = prog(:($after + sum(s4_nine!.(rows)))),
    entry = prog(:(r = rows[1]), :(s4_nine!.(rows)), :(r[1] + r[2])), alias = prog(:(o = rows), :(s4_nine!.(rows)), :(o[1][1] + o[2][2])),
    held = :(begin a = 2 .* x; rows = [a, a]; s4_nine!.(rows); a[1] + a[2] end), view = :(begin a = 2 .* x; s4_nine!.([view(a, 1:2), view(a, 3:4)]); a[1] + 10a[3] end),
    input = :(begin rows = [x, 2 .* x]; y = s4_nine!.(copy.(rows)); y[1] + x[1] end), copies = prog(:(y = s4_nine!.(copy.(rows))), :(y[1] + $after)),
    ownrow = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] = 1.0; r = rows[1]; y = s4_nine!.(rows); r[1] + rows[1][1] + 10y[2] end),
    ownalias = :(begin c = [copy(x) for k in 1:2]; r = c[2]; y = s4_nine!.(c); r[1] + c[1][1] + y[1] + 10y[2] end),
    ownrowc = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] = 1.0; r = rows[1]; y = [s4_nine!(q) for q in rows]; r[1] + rows[1][1] + 10y[2] end),
    ownaliasc = :(begin c = [copy(x) for k in 1:2]; r = c[2]; y = [s4_nine!(q) for q in c]; r[1] + c[1][1] + y[1] + 10y[2] end),
    ownplain = :(begin c = [copy(x) for k in 1:2]; y = s4_nine!.(c); c[1][1] + 10c[2][1] + y[1] end),
    nested = :(begin rows = [[2 .* x, 3 .* x], [x .+ 1]]; y = s4_all_sum!.(rows); y[1] + rows[1][1][1] + 10rows[2][1][1] end),
    nestedgone = :(begin rows = [[2 .* x, 3 .* x], [x .+ 1]]; y = s4_all_sum!.(rows); y[1] + 10y[2] end),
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

runall(bodies, (:H, :P), :r11s4)
end

error("compare the verdicts with main")
