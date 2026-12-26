module R10v3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
# functions that are given, and what they write
@traceable v3_nine!(q) = begin q[1] = 9.0; q[2] end
@traceable v3_double(q) = begin q = 2 .* q; q[1] = 0.0; sum(q) end
@traceable v3_sorted(q) = begin r = sort(q); r[1] = 0.0; sum(r) end
@traceable v3_call(f, q) = f(q)
@traceable v3_callr(q, f) = f(q)
@traceable v3_each(f, rows) = f.(rows)
@traceable v3_each2(f, rows) = v3_each(f, rows)
@traceable v3_eachk(rows; f = sum) = f.(rows)
@traceable v3_eachd(rows, f = v3_nine!) = f.(rows)
@traceable v3_wrap(f) = q -> f(q)
@traceable v3_total(f, rows) = begin y = f.(rows); sum(y) end
@traceable v3_twice(f, rows) = begin y = f.(rows); z = f.(rows); y[1] + 10z[1] end
@traceable v3_mapsum(f, g) = sum(sum(f.(rr)) for rr in g)
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
L = :(q -> (q[1] = 9.0; q[2])); R = :(rows[1][1] + 10rows[2][1])
bodies = (
    # writers
    two = prog(:(y = v3_each2($L, rows)), R), two2 = prog(:(y = v3_each2(v3_nine!, rows)), R), kw = prog(:(y = v3_eachk(rows; f = v3_nine!)), R), kwl = prog(:(y = v3_eachk(rows; f = $L)), R), def = prog(:(y = v3_eachd(rows)), R),
    wrap = prog(:(y = v3_wrap(v3_nine!).(rows)), R), wrapn = prog(:(g = v3_wrap(v3_nine!)), :(y = g.(rows)), R), callr = prog(:(y = v3_callr.(rows, v3_nine!)), R), callrl = prog(:(y = v3_callr.(rows, $L)), R),
    loopf = prog(:(for f in (v3_nine!, sum); f.(rows); end), R), tupf = prog(:(fs = (v3_nine!, sum)), :(y = fs[1].(rows)), R), recl = prog(:(r = (f = $L, c = 1.0)), :(y = r.f.(rows)), R), fix = prog(:(y = Base.Fix1(v3_call, v3_nine!).(rows)), R),
    captf = prog(:(f! = v3_nine!), :(h = rr -> f!.(rr)), :(y = h(rows)), R), captl = prog(:(f! = $L), :(h = rr -> f!.(rr)), :(y = h(rows)), R), locf = prog(:(h(rr) = v3_nine!.(rr)), :(y = h(rows)), R), locg = prog(:(h(f, rr) = f.(rr)), :(y = h($L, rows)), R),
    eachg = prog(:(g = [rows]), :(y = v3_each.($L, g)), R), eachgr = prog(:(g = [rows]), :(y = v3_each.(Ref($L), g)), R), eachgn = prog(:(g = [rows]), :(y = v3_each.(Ref(v3_nine!), g)), R), comp = prog(:(g = [rows]), :(y = [v3_each($L, rr) for rr in g]), R),
    sumg = prog(:(g = [rows]), :(y = sum.($L, g)), R), sumgr = prog(:(g = [rows]), :(y = sum.(Ref(v3_nine!), g)), R), mapg = prog(:(g = [rows]), :(y = map.($L, g)), R), pipeg = prog(:(g = [rows]), :(y = g .|> (rr -> v3_nine!.(rr))), R), pipeg2 = prog(:(g = [rows]), :(y = g .|> (rr -> sum(v3_nine!, rr))), R),
    twice = prog(:(y = v3_twice($L, rows)), :(y)), once = prog(:(y = v3_total($L, rows)), :(y)), capt = prog(:(c = zeros(4)), :(y = v3_each(q -> (c[1] += q[1]; q[2]), rows)), :(c[1] + y[1])), captn = prog(:(c = zeros(4)), :(f(q) = (c[1] += q[1]; q[2])), :(y = f.(rows)), :(c[1] + y[1])),
    deepc = prog(:(y = v3_each($L, [copy(r) for r in rows])), :(y[1] + 10y[2] + $R)), msum = prog(:(g = [rows]), :(y = v3_mapsum($L, g)), R), setc = prog(:(y = v3_each(q -> (q .= 9.0; q[2]), rows)), R), sortb = prog(:(y = v3_each(sort!, rows)), R),
    # no writers: everyday
    nsum = prog(:(y = v3_each(q -> sum(abs2, q), rows)), :(y[1] + 10y[2] + $R)), ndouble = prog(:(y = v3_each(v3_double, rows)), :(y[1] + 10y[2] + $R)), nsorted = prog(:(y = v3_each(v3_sorted, rows)), :(y[1] + 10y[2] + $R)), nsortl = prog(:(y = v3_each(q -> (r = copy(q); r[1] = 0.0; sum(r)), rows)), :(y[1] + 10y[2] + $R)),
    nreb = prog(:(y = v3_each(q -> (q = 2 .* q; q[1] = 0.0; sum(q)), rows)), :(y[1] + 10y[2] + $R)), npipe = prog(:(y = rows .|> v3_double), :(y[1] + 10y[2] + $R)), npipel = prog(:(y = rows .|> (q -> (r = 2 .* q; r[1] = 0.0; sum(r)))), :(y[1] + 10y[2] + $R)),
    nsumg = prog(:(g = [rows, [x .+ 1]]), :(y = sum.(v3_double, g)), :(y[1] + 10y[2] + $R)), nsumgl = prog(:(g = [rows, [x .+ 1]]), :(y = sum.(q -> (r = copy(q); r[1] = 0.0; sum(r)), g)), :(y[1] + 10y[2] + $R)), nmapg = prog(:(g = [rows, [x .+ 1]]), :(y = map.(sum, g)), :(y[1][1] + 10y[2][1] + $R)),
    nrows = prog(:(y = v3_each(q -> 2 .* q, rows)), :(y[1][1] = 5.0), :(y[1][1] + y[2][2] + $R)), nmax = prog(:(y = v3_total(maximum, rows)), :(y + $R)), nlen = prog(:(y = v3_each(length, rows)), :(y[1] + $R)), nscale = prog(:(c = 2.0), :(y = v3_each(q -> c * sum(q), rows)), :(y[1] + 10y[2] + $R)),
    nlocal = prog(:(norm2(q) = sqrt(sum(abs2, q))), :(y = norm2.(rows)), :(y[1] + 10y[2] + $R)), nwrap = prog(:(y = v3_wrap(sum).(rows)), :(y[1] + 10y[2] + $R)), ncallr = prog(:(y = v3_callr.(rows, sum)), :(y[1] + 10y[2] + $R)), ntwo = prog(:(y = v3_call.(v3_double, rows)), :(y[1] + 10y[2] + $R)),
    nkw = prog(:(y = v3_eachk(rows)), :(y[1] + 10y[2] + $R)), narg = prog(:(y = ((q, c) -> c * sum(q)).(rows, [1.0, 2.0])), :(y[1] + 10y[2] + $R)), nargs = prog(:(y = ((q, r) -> (t = q .* r; t[1] = 0.0; sum(t))).(rows, reverse([rows[1], rows[2]]))), :(y[1] + 10y[2] + $R)),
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

runall(bodies, (:H, :P), :r10v3)
end

error("compare the verdicts with main")
