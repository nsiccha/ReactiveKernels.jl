module R9l4
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable l4_zero!(a) = begin a[end] = 0.0; nothing end
@traceable l4_scale!(a, c) = begin for i in 1:length(a); a[i] = a[i] * c; end; a end
@traceable l4_med!(a) = begin sort!(a); (a[2] + a[3]) / 2 end
@traceable l4_med(a) = begin b = sort(a); (b[2] + b[3]) / 2 end
@traceable l4_med2(a) = begin b = copy(a); sort!(b); (b[2] + b[3]) / 2 end
@traceable l4_med3(a) = begin a = copy(a); a[1] = 0.0; sum(a) end
@traceable l4_med4(a) = begin a = a .- a[1]; for i in 1:length(a); a[i] = abs(a[i]); end; sum(a) end
@traceable l4_acc!(a, t) = begin t[1] += sum(a); a[1] end
@traceable l4_loop(v) = begin s = 0.0; for q in v; s = 2s + q; l4_zero!(v); end; s end
@traceable l4_loop2(v, w) = begin s = 0.0; for q in v; s = 2s + q; l4_zero!(w); end; s end
@traceable l4_loop3(v) = begin s = 0.0; for q in v; s = 2s + q; v = l4_scale!(v, 0.5); end; s end
@traceable l4_loop4(r) = begin s = 0.0; for q in r.a; s = 2s + q; l4_zero!(r.a); end; s end
@traceable l4_loop5(v) = begin for i in 1:length(v); v = copy(v); v[i] = v[i] / 2; end; v end
@traceable l4_max(v, lo) = begin for i in eachindex(v); if v[i] < lo; v = copy(v); v[i] = lo; end; end; v end
@traceable l4_max2(v, lo) = begin copied = false; for i in eachindex(v); if v[i] < lo; if !copied; v = copy(v); copied = true; end; v[i] = lo; end; end; v end
@traceable l4_kw(v; c = 2.0) = begin v = c .* v; for i in 2:length(v); v[i] += v[i-1]; end; v[end] end
bodies = (
    med = :(begin rows = [2 .* x, 3 .* x]; y = l4_med.(rows); y[1] + 10y[2] + rows[1][1] end),
    medw = :(begin rows = [2 .* x, 3 .* x]; y = l4_med!.(rows); y[1] + 10y[2] end),
    medwc = :(begin rows = [2 .* x, 3 .* x]; y = [l4_med!(r) for r in rows]; y[1] + 10y[2] end),
    medwm = :(begin rows = [2 .* x, 3 .* x]; y = map(l4_med!, rows); y[1] + 10y[2] end),
    medwl = :(begin rows = [2 .* x, 3 .* x]; y = Float64[]; for r in rows; push!(y, l4_med!(r)); end; y[1] + 10y[2] end),
    medwf = :(begin rows = [copy(x) for k in 1:2]; y = l4_med!.(rows); y[1] + 10y[2] + rows[1][1] end),
    medwt = :(begin y = l4_med!.([2 .* x, 3 .* x]); y[1] + 10y[2] end),
    medwg = :(begin y = l4_med!.([k .* x for k in 1:3]); y[1] + 10y[2] end),
    medws = :(begin y = sum(l4_med!.([k .* x for k in 1:3])); y end),
    med2 = :(begin rows = [2 .* x, 3 .* x]; y = l4_med2.(rows); y[1] + 10y[2] + rows[1][1] end),
    med3 = :(begin rows = [2 .* x, 3 .* x]; y = l4_med3.(rows); y[1] + 10y[2] + rows[1][1] end),
    med4 = :(begin rows = [2 .* x, 3 .* x]; y = l4_med4.(rows); y[1] + 10y[2] + rows[1][1] end),
    medlam = :(begin rows = [2 .* x, 3 .* x]; y = (r -> (b = copy(r); b[1] = 0.0; sum(b))).(rows); y[1] + 10y[2] + rows[1][1] end),
    acc = :(begin rows = [2 .* x, 3 .* x]; t = zeros(1); y = l4_acc!.(rows, Ref(t)); y[1] + 10y[2] + t[1] end),
    scaled = :(begin rows = [2 .* x, 3 .* x]; y = l4_scale!.(rows, 0.5); y[1][1] + 10y[2][2] end),
    scaledc = :(begin rows = [2 .* x, 3 .* x]; y = l4_scale!.(copy.(rows), 0.5); y[1][1] + 10y[2][2] + rows[1][1] end),
    scaledk = :(begin rows = [2 .* x, 3 .* x]; y = l4_scale!.(rows, [0.5, 2.0]); y[1][1] + 10y[2][2] end),
    kwd = :(begin rows = [2 .* x, 3 .* x]; y = l4_kw.(rows; c = 3.0); y[1] + 10y[2] + rows[1][1] end),
    kwd2 = :(begin rows = [2 .* x, 3 .* x]; y = l4_kw.(rows); y[1] + 10y[2] + rows[1][1] end),
    ploop = :(begin v = 2 .* x; s = l4_loop(v); s + 100v[4] end),
    ploop2 = :(begin v = 2 .* x; s = l4_loop2(v, v); s + 100v[4] end),
    ploop3 = :(begin v = 2 .* x; s = l4_loop3(v); s + 100v[4] end),
    ploop4 = :(begin r = (a = 2 .* x, b = 1.0); s = l4_loop4(r); s + 100r.a[4] end),
    ploop5 = :(begin v = 2 .* x; w = l4_loop5(v); sum(w) + 100v[4] end),
    pmax = :(begin v = 2 .* x; w = l4_max(v, 0.5); sum(w) + 100v[4] end),
    pmax2 = :(begin v = 2 .* x; w = l4_max2(v, 0.5); sum(w) + 100v[4] end),
    hdr_find = :(begin v = 2 .* x; for i in findall(v .> 1); v = copy(v); v[i] = 1.0; end; sum(v) end),
    hdr_sort = :(begin v = 2 .* x; for i in sortperm(v); v = copy(v); v[i] += i; end; sum(v .* v) end),
    hdr_half = :(begin v = 2 .* x; for i in 1:length(v) ÷ 2; v = copy(v); v[i] += i; end; sum(v .* v) end),
    hdr_other = :(begin v = 2 .* x; w = copy(v); for i in 1:length(v); w = copy(w); w[i] += i; end; sum(w .* v) end),
    hdr_two = :(begin v = 2 .* x; for i in 2:length(v), j in 1:i-1; v = copy(v); v[i] += v[j]; end; sum(v) end),
    hdr_while = :(begin v = 2 .* x; i = 0; while i < length(v); i += 1; v = copy(v); v[i] += 1; end; sum(v) end),
    hdr_vec = :(begin v = 2 .* x; for i in 1:length(v); v = [v[j] + (i == j) for j in 1:length(v)]; v[1] += 1; end; sum(v) end),
    hdr_dot = :(begin v = 2 .* x; for i in 1:length(v); v = v .+ i; v[1] += 1; end; sum(v) end),
    hdr_dot2 = :(begin v = 2 .* x; for i in 1:length(v); v = v .+ i; l4_scale!(v, 0.5); end; sum(v) end),
    hdr_if = :(begin v = 2 .* x; for i in 1:length(v); if v[i] < 1; v = copy(v); v[i] = 1.0; end; end; sum(v) end),
    hdr_ifdot = :(begin v = 2 .* x; for i in 1:length(v); if v[i] < 1; v = v .+ 1; v[i] = 1.0; end; end; sum(v) end),
    hdr_rowsc = :(begin rows = [2 .* x, 3 .* x]; for i in 1:length(rows); rows = copy(rows); rows[i] = i .* x; end; rows[1][1] + rows[2][1] end),
    hdr_dict = :(begin d = Dict(1 => 2.0, 2 => 3.0); for k in 1:length(d); d = copy(d); d[k] = x[k]; end; d[1] + 10d[2] end),
    # exchanged entries
    mov1 = :(begin rows = [2 .* x, 3 .* x]; f!() = (t = rows[1]; rows[1] = rows[2]; rows[2] = t; 5.0); rows[1][2] = f!(); rows[1][2] + 10rows[2][2] end),
    mov2 = :(begin rows = [2 .* x, 3 .* x]; g() = rows[2][1] + 1; rows[1][2] = g(); rows[1][2] + 10rows[2][2] end),
    mov3 = :(begin rows = [2 .* x, 3 .* x]; f!(k) = (rows[k] = k .* x; 5.0); rows[1][2] = f!(2); rows[1][2] + 10rows[2][2] end),
    # views of lists
    lv1 = :(begin rows = [k .* x for k in 1:4]; v = view(rows, 2:3); s = sum(r[1] for r in v); v[1] = 9 .* x; s + rows[2][1] + v[2][2] end),
    lv2 = :(begin rows = [k .* x for k in 1:4]; v = view(rows, 2:3); y = sum.(v); w = [r .+ 1 for r in v]; y[1] + w[2][1] + length(v) end),
    lv3 = :(begin rows = [k .* x for k in 1:4]; o = [3, 1]; v = view(rows, o); rows[3] = 7 .* x; e = v[1]; e[1] + v[2][1] end),
    lv4 = :(begin rows = [k .* x for k in 1:4]; s = 0.0; for r in view(rows, 1:2); s = 2s + r[1]; rows[2] = 9 .* x; end; s end),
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

runall(bodies, (:H,), :r9l4)
end

error("compare the verdicts with main")
