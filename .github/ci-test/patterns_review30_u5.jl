module R10u5
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u5_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable u5_set!(q, c) = begin q[1] = c; sum(q) end
@traceable u5_from!(q, p) = begin q[1] = p[2]; sum(q) end
@traceable u5_app(f, rows) = f.(rows)
@traceable u5_app2(f, rows) = sum(f.(rows))
@traceable u5_norm(r) = r ./ sum(r)
@traceable u5_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable u5_devr(a) = begin a = a .- a[1]; a[2] = 0.0; a end
@traceable u5_two!(q) = begin q[1] = 9.0; q[2] end
@traceable u5_recm!(r) = begin r.m[1] = 9.0; r.s end
@traceable u5_ret!(q) = begin q[1] = 9.0; q end
prog(parts...) = Expr(:block, :(rows = [2 .* x, 3 .* x]), parts...)
after = :(rows[1][1] + 10rows[2][1])
bodies = (
    fused = prog(:(y = u5_nine!.(rows) .+ first.(rows)), :(y[1] + 100y[2] + $after)),
    fused2 = :(begin r = 2 .* x; rows = [r, r]; y = first.(rows) .+ u5_nine!.(rows); y[1] + 100y[2] + r[1] end),
    fused3 = prog(:(y = first.(rows) .+ u5_nine!.(rows)), :(y[1] + 100y[2] + $after)),
    store = prog(:(y = zeros(2)), :(y .= u5_nine!.(rows)), :(y[1] + 100y[2] + $after)),
    store2 = prog(:(y = ones(2)), :(y .+= u5_nine!.(rows)), :(y[1] + 100y[2] + $after)),
    half = prog(:(y = u5_nine!.(rows) ./ 2), :(y[1] + 100y[2] + $after)),
    sumd = prog(:(sum(u5_nine!.(rows)) + $after)), sumd2 = prog(:(y = maximum(u5_nine!.(rows))), :(y + $after)),
    sliced = prog(:(y = u5_nine!.(rows[1:1])), :(y[1] + $after)), rev = prog(:(y = u5_nine!.(reverse(rows))), :(y[1] + $after)),
    filt = prog(:(y = u5_nine!.(filter(r -> r[1] > 1.2, rows))), :(y[1] + $after)), lst = prog(:(y = u5_nine!.([rows[1], 5 .* x])), :(y[1] + 10y[2] + $after)),
    dictv = :(begin d = Dict(1 => 2 .* x); y = u5_nine!.(collect(values(d))); y[1] + d[1][1] end),
    cols = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; y = u5_nine!.(eachcol(A)); y[1] + 10y[2] + A[1, 1] + A[1, 2] end),
    rowsm = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; y = u5_nine!.(eachrow(A)); y[1] + 10y[2] + A[1, 1] + A[2, 1] end),
    tup = :(begin a = 2 .* x; b = 3 .* x; y = u5_nine!.((a, b)); y[1] + 10y[2] + a[1] + b[1] end), lit = :(begin a = 2 .* x; b = 3 .* x; y = u5_nine!.([a, b]); y[1] + 10y[2] + a[1] + b[1] end),
    set = prog(:(y = u5_set!.(rows, [4.0, 5.0])), :(y[1] + 100y[2] + $after)), set2 = prog(:(y = u5_set!.(rows, first.(rows) .+ 1)), :(y[1] + 100y[2] + $after)), set3 = prog(:(y = u5_set!.(rows, 7.0)), :(y[1] + 100y[2] + $after)),
    refa = :(begin a = 2 .* x; y = u5_set!.(Ref(a), [4.0, 5.0]); y[1] + 100y[2] + a[1] end), refa2 = :(begin a = 2 .* x; y = u5_from!.([2 .* x, 3 .* x], Ref(a)); y[1] + 100y[2] + a[1] end),
    from = prog(:(y = u5_from!.(rows, reverse(rows))), :(y[1] + 100y[2] + $after)), fromself = prog(:(y = u5_from!.(rows, rows)), :(y[1] + 100y[2] + $after)),
    recl = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; y = (r -> u5_nine!(r.m) * r.s).(rs); y[1] + 100y[2] + rs[1].m[1] + 10rs[2].m[1] end),
    recn = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; y = u5_recm!.(rs); y[1] + 100y[2] + rs[1].m[1] + 10rs[2].m[1] end),
    recf = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; y = u5_nine!.(getfield.(rs, :m)); y[1] + 100y[2] + rs[1].m[1] + 10rs[2].m[1] end),
    recw = :(begin r = (rows = [2 .* x, 3 .* x], n = 1.0); y = u5_nine!.(r.rows); y[1] + r.rows[1][1] + r.n end),
    shal = prog(:(y = u5_nine!.(copy(rows))), :(y[1] + $after)), deepd = prog(:(y = u5_nine!.(deepcopy(rows))), :(y[1] + $after)), compd = prog(:(y = u5_nine!.([copy(r) for r in rows])), :(y[1] + $after)), dotd = prog(:(y = u5_nine!.(2 .* rows)), :(y[1] + $after)),
    mapd = prog(:(y = map(u5_nine!, rows)), :(y[1] + 100y[2] + $after)), bcast = prog(:(y = broadcast(u5_nine!, rows)), :(y[1] + 100y[2] + $after)), pipe = prog(:(y = rows .|> u5_nine!), :(y[1] + 100y[2] + $after)),
    app = prog(:(y = u5_app(u5_nine!, rows)), :(y[1] + 100y[2] + $after)), app2 = prog(:(y = u5_app2(u5_nine!, rows)), :(y + $after)), appl = prog(:(y = u5_app(q -> (q[1] = 9.0; q[2]), rows)), :(y[1] + 100y[2] + $after)),
    locn = prog(:(f = u5_nine!), :(y = f.(rows)), :(y[1] + 100y[2] + $after)), locf = prog(:(f(q) = (q[1] = 9.0; q[2])), :(y = f.(rows)), :(y[1] + 100y[2] + $after)), locl = prog(:(f = q -> (q[1] = 9.0; q[2])), :(y = f.(rows)), :(y[1] + 100y[2] + $after)),
    comp = prog(:(y = (sum ∘ u5_ret!).(rows)), :(y[1] + 100y[2] + $after)), nest = prog(:(y = sum.(u5_ret!.(rows))), :(y[1] + 100y[2] + $after)), ret = prog(:(z = u5_ret!.(rows)), :(z[1][2] = 4.0), :(z[1][1] + rows[1][2] + $after)),
    gen = prog(:(y = [sum(u5_nine!.(rr)) for rr in [rows]]), :(y[1] + $after)), cond = prog(:(s = 0.0), :(if any(u5_nine!.(rows) .> 3); s = 1.0; end), :(s + $after)), whil = prog(:(k = 0), :(while sum(u5_nine!.(rows)) > 0 && k < 2; k += 1; end), :(k + $after)),
    at = prog(:(y = @. u5_nine!(rows)), :(y[1] + 100y[2] + $after)), alias = prog(:(r = rows[1]), :(y = u5_nine!.(rows)), :(y[1] + r[1] + $after)), capt = prog(:(g(k) = sum(u5_nine!.(rows)) * k), :(y = g(2.0)), :(y + $after)),
    capd = :(begin a = 2 .* x; y = (k -> (a[k] = 0.0; k)).(1:2); y[1] + y[2] + a[1] + a[2] + a[4] end), capd2 = :(begin a = 2 .* x; f!(k) = (a[k] = 0.0; k); f!.(1:2); a[1] + a[2] + a[4] end),
    norm = prog(:(y = u5_norm.(rows)), :(y[1][1] = 4.0), :(y[1][1] + y[2][2] + $after)), dev = prog(:(y = u5_dev.(rows)), :(y[1] + 100y[2] + $after)), devr = prog(:(y = u5_devr.(rows)), :(y[1][1] = 4.0), :(y[1][1] + y[2][2] + $after)),
    devs = prog(:(y = sum(u5_dev.(rows))), :(y + $after)), devm = prog(:(y = map(u5_dev, rows)), :(y[1] + 100y[2] + $after)), devc = prog(:(y = [u5_dev(r) for r in rows]), :(y[1] + 100y[2] + $after)),
    sortd = prog(:(sort!.(rows)), after), revd = prog(:(reverse!.(rows)), after), pushd = prog(:(push!.(rows, 1.0)), :(length(rows[1]) + $after)), fil = prog(:(fill!.(rows, 1.0)), after), setd = prog(:(setindex!.(rows, 9.0, 1)), after), appd = prog(:(append!.(rows, [x, x])), :(length(rows[1]) + sum(rows[2]) + $after)),
    get = prog(:(y = getindex.(rows, 2)), :(y[1] + 100y[2] + $after)), lens = prog(:(y = length.(rows)), :(y[1] + 100y[2] + $after)), maxs = prog(:(y = maximum.(rows)), :(y[1] + 100y[2] + $after)), sums = prog(:(y = sum.(abs2, rows)), :(y[1] + 100y[2] + $after)), cop = prog(:(y = copy.(rows)), :(y[1][1] = 8.0), :(y[1][1] + $after)), srt = prog(:(y = sort.(rows)), :(y[1][1] = 8.0), :(y[1][1] + y[2][1] + $after)),
    ragged = :(begin rows = [x[1:2], x[1:3]]; y = u5_dev.(rows); y[1] + 100y[2] + rows[1][2] end), ragged2 = :(begin rows = [x[1:2], x[1:3]]; y = u5_nine!.(rows); y[1] + 100y[2] + rows[1][1] end), empt = :(begin rows = Vector{Float64}[]; y = u5_nine!.(rows); length(y) + x[1] end),
    inputr = :(begin rows = [x, 2 .* x]; y = u5_dev.(rows); y[1] + 100y[2] + x[2] end), groups = :(begin rows = [Float64[] for _ in 1:2]; for (i, q) in enumerate(x); push!(rows[mod1(i, 2)], q); end; y = u5_dev.(rows); y[1] + 100y[2] + rows[1][2] end),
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

runall(bodies, (:H, :P, :D), :r10u5)
end

error("compare the verdicts with main")
