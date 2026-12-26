module R9c1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable c1_zero!(a) = begin a[end] = 0.0; nothing end
@traceable c1_scale!(a, c) = begin for i in 1:length(a); a[i] = a[i] * c; end; a end
@traceable c1_cow(v, lo) = begin for i in eachindex(v); if v[i] < lo; v = copy(v); v[i] = lo; end; end; v end
@traceable c1_cown(v, lo) = begin n = length(v); for i in 1:n; if v[i] < lo; v = copy(v); v[i] = lo; end; end; v end
@traceable c1_each(v) = begin for i in 1:length(v); v = copy(v); v[i] = v[i] / 2; end; v end
@traceable c1_eachn(v) = begin n = length(v); for i in 1:n; v = copy(v); v[i] = v[i] / 2; end; v end
@traceable c1_dev(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable c1_dev2(a) = begin b = a .- a[1]; b[2] = 0.0; sum(b) end
@traceable c1_dev3(a) = begin a = a .- a[1]; sum(a) end
@traceable c1_sorted(a) = begin a = sort(a); a[1] = 0.0; a[2] + a[3] end
@traceable c1_slice(a) = begin a = a[1:3]; a[1] = 0.0; sum(a) end
@traceable c1_tail(a, c) = begin a = c > 1 ? a ./ c : 2 .* a; for i in 2:length(a); a[i] += a[i-1]; end; a[end] end
@traceable c1_pushes(a) = begin a = 2 .* a; push!(a, 1.0); sum(a) end
@traceable c1_abs(a) = begin for i in 1:length(a); a = copy(a); a[i] = abs(a[i]); end; sum(a) end
bodies = (
    # each pair: header with `1:n`, header that measures the array
    cown = :(begin v = 2 .* x; w = c1_cown(v, 0.5); sum(w) + 100v[3] end),
    cow = :(begin v = 2 .* x; w = c1_cow(v, 0.5); sum(w) + 100v[3] end),
    eachn = :(sum(c1_eachn(x))),
    each = :(sum(c1_each(x))),
    ifn = :(begin v = 2 .* x; n = 4; for i in 1:n; if v[i] < 1; v = copy(v); v[i] = 1.0; end; end; sum(v) end),
    ifl = :(begin v = 2 .* x; for i in 1:length(v); if v[i] < 1; v = copy(v); v[i] = 1.0; end; end; sum(v) end),
    halfn = :(begin v = 2 .* x; n = length(v) ÷ 2; for i in 1:n; v = copy(v); v[i] += i; end; sum(v .* v) end),
    halfl = :(begin v = 2 .* x; for i in 1:length(v) ÷ 2; v = copy(v); v[i] += i; end; sum(v .* v) end),
    sortn = :(begin v = 2 .* x; o = sortperm(v); for i in o; v = copy(v); v[i] += i; end; sum(v .* v) end),
    sortl = :(begin v = 2 .* x; for i in sortperm(v); v = copy(v); v[i] += i; end; sum(v .* v) end),
    readn = :(begin v = 2 .* x; s = 0.0; n = 4; for i in 1:n; if i == 3; v = v .+ 1; end; s += c1_dev(v); end; s end),
    readl = :(begin v = 2 .* x; s = 0.0; for i in 1:length(v); if i == 3; v = v .+ 1; end; s += c1_dev(v); end; s end),
    rowsn = :(begin rows = [2 .* x, 3 .* x]; n = 2; for i in 1:n; rows = copy(rows); rows[i] = i .* x; end; rows[1][1] + rows[2][1] end),
    rowsl = :(begin rows = [2 .* x, 3 .* x]; for i in 1:length(rows); rows = copy(rows); rows[i] = i .* x; end; rows[1][1] + rows[2][1] end),
    f32n = :(begin v = Float32.(x); n = 4; for i in 1:n; v = copy(v); v[i] = v[i] / 3; end; Float64(sum(v)) end),
    # dotted calls over rows of functions that write only into arrays of their own
    dev = :(begin rows = [2 .* x, 3 .* x]; y = c1_dev.(rows); y[1] + 10y[2] end),
    devc = :(begin rows = [2 .* x, 3 .* x]; y = [c1_dev(r) for r in rows]; y[1] + 10y[2] + rows[1][1] end),
    dev2 = :(begin rows = [2 .* x, 3 .* x]; y = c1_dev2.(rows); y[1] + 10y[2] end),
    dev3 = :(begin rows = [2 .* x, 3 .* x]; y = c1_dev3.(rows); y[1] + 10y[2] end),
    sorted = :(begin rows = [2 .* x, 3 .* x]; y = c1_sorted.(rows); y[1] + 10y[2] end),
    slice = :(begin rows = [2 .* x, 3 .* x]; y = c1_slice.(rows); y[1] + 10y[2] end),
    tail = :(begin rows = [2 .* x, 3 .* x]; y = c1_tail.(rows, 2.0); y[1] + 10y[2] end),
    tailr = :(begin rows = [x[1:i] for i in 1:4]; y = c1_tail.(rows, [1.0, 2.0, 3.0, 4.0]); sum(y) end),
    pushes = :(begin rows = [2 .* x, 3 .* x]; y = c1_pushes.(rows); y[1] + 10y[2] end),
    abss = :(begin rows = [2 .* x, 3 .* x]; y = c1_abs.(rows); y[1] + 10y[2] end),
    devtmp = :(sum(c1_dev.([k .* x for k in 1:3]))),
    devlam = :(begin rows = [2 .* x, 3 .* x]; y = (r -> c1_dev(r) + 1).(rows); y[1] + 10y[2] end),
    devlam2 = :(begin rows = [2 .* x, 3 .* x]; y = (r -> begin r = r .- r[1]; r[2] = 0.0; sum(r); end).(rows); y[1] + 10y[2] end),
    devrec = :(begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; y = (r -> c1_dev(r.m) * r.s).(rs); y[1] + 10y[2] end),
    # local functions broadcast over a vector of numbers
    loc = :(begin v = 2 .* x; f(a) = 2a; y = f.(v); y[1] + v[1] end),
    loc2 = :(begin v = 2 .* x; f = a -> 2a; y = f.(v); y[1] + v[1] end),
    loc3 = :(begin rows = [2 .* x, 3 .* x]; f(a) = sum(a); y = f.(rows); y[1] + 10y[2] end),
    # the names a loop header reads may be written by nothing in the body
    vecrows = :(begin rows = [2 .* x, 3 .* x]; s = 0.0; for r in vec(rows); s = 2s + r[1]; end; s end),
    vecstr = :(begin s = 0.0; for (i, q) in pairs(vec(2 .* x)); s = 2s + i * q; end; for q in vec(2 .* x)[2:3]; s += q; end; s end),
    vecA3 = :(begin A = [x[i] * j + k for i in 1:2, j in 1:3, k in 1:2]; s = 0.0; for q in vec(A); s = 0.5s + q; end; s end),
    vecadd = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for (i, q) in enumerate(vec(A)); if i == 2; A = A .+ 1; end; c1_scale!(vec(A), 0.5); s = 0.5s + q; end; s + sum(A) end),
    vecsum = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = 0.0; for q in vec(sum(A; dims = 1)); s = 0.5s + q; end; for q in vec(A * [1.0, 2.0]); s = 0.5s + q; end; s end),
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

runall(bodies, (:H,), :r9c1)
end

error("compare the verdicts with main")
