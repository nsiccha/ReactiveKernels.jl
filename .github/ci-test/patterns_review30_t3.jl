module R12t3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable t3_nine!(q) = begin q[1] = 9.0; q[2] end
@traceable t3_call(f, q) = f(q)
@traceable t3_each(f, rows) = f.(rows)
@traceable t3_eachkeep(f, rows) = begin y = f.(rows); y[1] + rows[1][1] end
@traceable t3_eachnew(f, rows) = begin r = [copy(q) for q in rows]; y = f.(r); y[1] + r[1][1] end
@traceable t3_double(q) = begin q = 2 .* q; q[1] = 0.0; sum(q) end
@traceable t3_row!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable t3_add!(rows) = begin push!(rows, [5.0]); nothing end
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
bodies = (
    pipe = prog(:(rows .|> t3_nine!), :(rows[1][1])), pipey = prog(:(y = rows .|> t3_nine!), :(y[1] + rows[1][1])), pipegone = prog(:(y = rows .|> t3_nine!), :(y[1] + 10y[2])),
    pipesum = prog(:(y = rows .|> sum), :(y[1] + 10y[2] + rows[1][1])), pipel = prog(:(y = rows .|> (q -> 2q[1])), :(y[1] + 10y[2] + rows[1][1])),
    call = prog(:(t3_call.(t3_nine!, rows)), :(rows[1][1])), callsum = prog(:(y = t3_call.(sum, rows)), :(y[2] + rows[1][1])), callnew = prog(:(y = t3_call.(t3_double, rows)), :(y[2] + rows[1][1])),
    each = prog(:(t3_each(q -> (q[1] = 9.0; q[2]), rows)), :(rows[1][1])), eachc = prog(:(c = 9.0), :(t3_each(q -> (q[1] = c; q[2]), rows)), :(rows[1][1])),
    eachg = prog(:(g(q) = (q[1] = 9.0; q[2])), :(t3_each(g, rows)), :(rows[1][1])), eachn = prog(:(t3_each(t3_nine!, rows)), :(rows[1][1])), eachsum = prog(:(y = t3_each(sum, rows)), :(y[1] + 10y[2] + rows[1][1])),
    eachl = prog(:(y = t3_each(q -> 2sum(q), rows)), :(y[1] + 10y[2] + rows[1][1])), eachdouble = prog(:(y = t3_each(t3_double, rows)), :(y[1] + 10y[2] + rows[1][1])),
    keep = prog(:(t3_eachkeep(t3_nine!, rows))), keepl = prog(:(t3_eachkeep(q -> (q[1] = 9.0; q[2]), rows))), new = prog(:(t3_eachnew(t3_nine!, rows))), newl = prog(:(t3_eachnew(q -> (q[1] = 9.0; q[2]), rows))),
    alias = prog(:(g = t3_nine!), :(y = g.(rows)), :(y[1] + rows[1][1])), aliasgone = prog(:(g = t3_nine!), :(y = g.(rows)), :(y[1] + 10y[2])),
    ref = prog(:(y = t3_call.(Ref(q -> (q[1] = 9.0; q[2])), rows)), :(y[1] + rows[1][1])), refn = prog(:(y = t3_call.(Ref(t3_nine!), rows)), :(y[1] + rows[1][1])),
    pushes = prog(:(rows .|> (q -> push!(q, 1.0))), :(length(rows[1]) + 0.0)), nested = prog(:(g = [rows, [x .+ 1]]), :(y = sum.(t3_nine!, g)), :(y[1] + y[2] + rows[1][1] + 10rows[2][1])),
    nestedsum = prog(:(g = [rows, [x .+ 1]]), :(y = map.(sum, g)), :(y[1][1] + y[2][1])), lambda = prog(:(f = q -> (q[1] = 9.0; q[2])), :(y = f.(rows)), :(y[1] + 10y[2])), local1 = prog(:(f(q) = 2q[1]), :(y = f.(rows)), :(y[1] + rows[2][1])),
    grown = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; t3_row!(rows); length(rows) < 3 && t3_add!(rows); end), :(s)),
    grown2 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; rows[2][1] = 7.0; length(rows) < 3 && t3_add!(rows); end), :(s)),
    grown3 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; length(rows) < 3 && t3_add!(rows); t3_row!(rows); end), :(s)),
    grown4 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; t3_row!(rows); r[1] > 100 && t3_add!(rows); end), :(s)),
    grown5 = prog(:(s = 0.0), :(for r in rows; s = 2s + r[1]; rows[2][1] = 7.0; length(rows) < 3 && push!(rows, [5.0]); end), :(s)),
    grown6 = prog(:(s = 0.0), :(o = rows[2]), :(for r in rows; s = 2s + r[1]; t3_row!(rows); length(rows) < 3 && t3_add!(rows); end), :(s + o[1])),
    grown7 = prog(:(s = 0.0), :(for k in 1:2; for r in rows; s = 2s + r[1]; t3_row!(rows); length(rows) < 3 && t3_add!(rows); end; end), :(s + length(rows))),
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

runall(bodies, (:H, :P), :r12t3)
end

error("compare the verdicts with main")
