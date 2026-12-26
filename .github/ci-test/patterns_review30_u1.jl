module R10u1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
struct U1S; m::Vector{Float64}; n::Float64; end
Base.:+(r::U1S, c::Float64) = U1S(r.m, r.n + c)
Base.:*(c::Float64, r::U1S) = U1S(r.m, c * r.n)
Base.:-(r::U1S) = U1S(r.m, -r.n)
Base.copy(r::U1S) = r
@traceable u1_same(a) = a
@traceable u1_nine!(a) = begin a[1] = 9.0; nothing end
@traceable u1_shadow(a) = begin copy(q) = q; a = copy(a); a[1] = 9.0; a[2] end
@traceable u1_shadow2(a) = begin sort = q -> q; a = sort(a); a[1] = 9.0; a[2] end
@traceable u1_shadow3(a) = begin copy = u1_same; a = copy(a); a[1] = 9.0; a[2] end
@traceable u1_given(a, copy) = begin a = copy(a); a[1] = 9.0; a[2] end
@traceable u1_given2(a; collect) = begin a = collect(a); a[1] = 9.0; a[2] end
@traceable u1_givenrows(a, copy) = begin a = copy(a); a[1][1] = 9.0; a[1][2] end
@traceable u1_plus(r) = begin r = r + 1.0; r.m[1] = 9.0; r.m[2] + r.n end
@traceable u1_times(r) = begin r = 2.0 * r; r.m[1] = 9.0; r.m[2] + r.n end
@traceable u1_minus(r) = begin r = -r; u1_nine!(r.m); r.m[2] + r.n end
@traceable u1_scopy(r) = begin r = copy(r); r.m[1] = 9.0; r.m[2] + r.n end
@traceable u1_dotplus(rs) = begin rs = rs .+ 1.0; rs[1].m[1] = 9.0; rs[1].m[2] + rs[1].n end
@traceable u1_before(rows) = begin g!(q) = (q[1] = 9.0; nothing); rows = copy(rows); g!(rows[1]); rows[1][2] end
@traceable u1_before2(rows) = begin g! = q -> (q[1] = 9.0; nothing); rows = reverse(rows); g!(rows[1]); rows[1][2] end
@traceable u1_before3(rows) = begin g!(q) = (q[1] = 9.0; nothing); rows = rows[1:2]; foreach(g!, rows); rows[1][2] end
@traceable u1_before4(rows) = begin g!(q) = (q[1][1] = 9.0; nothing); rows = collect(rows); g!(rows); rows[1][2] end
@traceable u1_fun(rows, g!) = begin rows = copy(rows); g!(rows[1]); rows[1][2] end
@traceable u1_fun2(rows, g) = begin rows = rows[1:2]; foreach(g, rows); rows[1][2] end
@traceable u1_fun3(rows, g) = begin rows = rows[1:2]; y = [g(r) for r in rows]; rows[1][2] end
@traceable u1_known(rows) = begin rows = copy(rows); rows[1][1] = 9.0; rows[1][2] end
@traceable u1_filter(rows) = begin rows = filter(r -> r[1] > 0, rows); rows[1][1] = 9.0; rows[1][2] end
@traceable u1_setidx(rows) = begin rows = copy(rows); setindex!(rows[1], 9.0, 1); rows[1][2] end
@traceable u1_setidxa(a) = begin a = u1_same(a); setindex!(a, 9.0, 1); a[2] end
@traceable u1_loop(rows) = begin rows = collect(rows); for r in rows; u1_nine!(r); end; rows[1][2] end
@traceable u1_enum(rows) = begin rows = copy(rows); for (i, r) in enumerate(rows); r[i] = 9.0; end; rows[1][2] end
@traceable u1_dots(rows) = begin rows = copy(rows); u1_nine!.(rows); rows[1][2] end
@traceable u1_entry(rows) = begin rows = 2 .* rows; r = rows[1]; r[1] = 9.0; rows[2] = r; rows[2][2] = 1.0; rows[1][2] end
@traceable u1_put(rows, w) = begin rows = 2 .* rows; rows[1] = w; rows[1][1] = 9.0; rows[2][1] end
@traceable u1_putold(rows) = begin o = rows; rows = 2 .* rows; rows[1] = o[1]; rows[1][1] = 9.0; rows[2][1] end
@traceable u1_pushold(rows) = begin o = rows[2]; rows = 2 .* rows; push!(rows, o); rows[3][1] = 9.0; rows[2][1] end
@traceable u1_wrap(a) = begin a = [a, 2 .* a]; a[1][1] = 9.0; a[2][1] end
@traceable u1_wrap2(a) = begin a = [a]; u1_nine!(a[1]); a[1][2] end
@traceable u1_wrap3(a) = begin a = fill(a, 2); u1_nine!(last(a)); a[1][2] end
@traceable u1_kw(; a) = begin a = 2 .* a; a[1] = 9.0; sum(a) end
@traceable u1_kwdef(a; b = a) = begin a = 2 .* a; b[1] = 9.0; sum(a) end
@traceable u1_def(a, b = a) = begin a = 2 .* a; a[1] = 5.0; b[1] = 9.0; sum(a) + b[2] end
@traceable u1_var(as...) = begin as = collect(as); as[1][1] = 9.0; as[1][2] end
@traceable u1_var2(as...) = begin as = 2 .* as; as[1][1] = 9.0; as[1][2] end
@traceable u1_swap(a, b) = begin a = 2 .* a; a, b = b, a; a[1] = 9.0; sum(a) + b[1] end
@traceable u1_two(a) = begin a = 2 .* a; b = a; b[1] = 9.0; sum(a) end
@traceable u1_twice(a, b) = begin a = a .+ 1; b[1] = 9.0; sum(a) + a[1] end
@traceable u1_closure(a) = begin g() = a[1]; a = 2 .* a; a[1] = 9.0; g() + a[2] end
@traceable u1_closure2(a) = begin g!(t) = (a[1] = t; nothing); g!(5.0); b = 2 .* a; b[2] = 9.0; b[1] + b[2] end
@traceable u1_closure3(a) = begin b = a; g!() = (b[1] = 5.0; nothing); a = 2 .* a; g!(); a[2] = 1.0; a[1] + b[1] end
@traceable u1_views(a) = @views begin a = a[1:3]; a[1] = 9.0; sum(a) end
@traceable u1_views2(a) = begin a = @views a[1:3]; a[1] = 9.0; sum(a) end
@traceable u1_views3(a) = begin a = @view a[1:3]; a[1] = 9.0; sum(a) end
@traceable u1_iden(a) = begin a = identity(a); a[1] = 9.0; sum(a) end
@traceable u1_conv(a) = begin a = convert(Vector{Float64}, a); a[1] = 9.0; sum(a) end
@traceable u1_uplus(a) = begin a = +a; a[1] = 9.0; sum(a) end
@traceable u1_mul1(a) = begin a = *(a); a[1] = 9.0; sum(a) end
@traceable u1_blockval(a) = begin a = begin a[2] = 3.0; 2 .* a end; a[1] = 9.0; sum(a) end
one(f, more...) = :(begin v = 2 .* x; y = $f(v, $(more...)); y + v[1] + 10v[2] end)
two(f, more...) = :(begin rows = [2 .* x, 3 .* x]; y = $f(rows, $(more...)); y + rows[1][1] + 10rows[2][1] + 100rows[2][2] end)
rec(f) = :(begin v = 2 .* x; r = U1S(v, 1.0); y = $f(r); y + r.m[1] + r.n end)
bodies = (
    shadow = one(:u1_shadow), shadow2 = one(:u1_shadow2), shadow3 = one(:u1_shadow3), given = one(:u1_given, :u1_same), given2 = :(begin v = 2 .* x; y = u1_given2(v; collect = u1_same); y + v[1] end),
    givenrows = two(:u1_givenrows, :u1_same),
    plus = rec(:u1_plus), times = rec(:u1_times), minus = rec(:u1_minus), scopy = rec(:u1_scopy),
    dotplus = :(begin rs = [U1S(2 .* x, 1.0), U1S(3 .* x, 2.0)]; y = u1_dotplus(rs); y + rs[1].m[1] end),
    before = two(:u1_before), before2 = two(:u1_before2), before3 = two(:u1_before3), before4 = two(:u1_before4), fun = two(:u1_fun, :u1_nine!), fun2 = two(:u1_fun2, :u1_nine!), fun3 = two(:u1_fun3, :u1_nine!),
    funl = :(begin rows = [2 .* x, 3 .* x]; y = u1_fun(rows, q -> (q[1] = 9.0; nothing)); y + rows[1][1] end),
    known = two(:u1_known), filter = two(:u1_filter), setidx = two(:u1_setidx), setidxa = one(:u1_setidxa), loop = two(:u1_loop), enum = two(:u1_enum), dots = two(:u1_dots), entry = two(:u1_entry),
    put = :(begin rows = [2 .* x, 3 .* x]; w = 4 .* x; y = u1_put(rows, w); y + rows[1][1] + 10w[1] end), putold = two(:u1_putold), pushold = two(:u1_pushold),
    wrap = one(:u1_wrap), wrap2 = one(:u1_wrap2), wrap3 = one(:u1_wrap3),
    kw = :(begin v = 2 .* x; y = u1_kw(; a = v); y + v[1] end), kwdef = one(:u1_kwdef), def = one(:u1_def), var = :(begin v = 2 .* x; w = 3 .* x; y = u1_var(v, w); y + v[1] + 10w[1] end), var2 = :(begin v = 2 .* x; w = 3 .* x; y = u1_var2(v, w); y + v[1] + 10w[1] end),
    swap = :(begin v = 2 .* x; w = 3 .* x; y = u1_swap(v, w); y + v[1] + 10w[1] end), twon = one(:u1_two), twice = :(begin v = 2 .* x; y = u1_twice(v, v); y + v[1] end),
    closure = one(:u1_closure), closure2 = one(:u1_closure2), closure3 = one(:u1_closure3), views = one(:u1_views), views2 = one(:u1_views2), views3 = one(:u1_views3), iden = one(:u1_iden), conv = one(:u1_conv), uplus = one(:u1_uplus), mul1 = one(:u1_mul1), blockval = one(:u1_blockval),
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

runall(bodies, (:H, :P, :D), :r10u1)
end

error("compare the verdicts with main")
