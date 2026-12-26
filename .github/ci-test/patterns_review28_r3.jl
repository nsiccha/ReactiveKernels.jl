module R11A
using ReactiveKernels, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable r11_longer!(v, t) = begin push!(v, t); nothing end
@traceable r11_swap!(r) = begin r[1], r[2] = r[2], r[1]; nothing end
bodies = (;
    push = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; push!(v, 2.0); end; sum(v) + length(v) end),
    push_new = :(begin v = copy(x); let v = v; push!(v, 2.0); end; sum(v) + length(v) end),
    push_after = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; push!(v, 2.0); end; push!(v, 3.0); sum(v) + length(v) end),
    push_value = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); t = let v = v; push!(v, 2.0); sum(v); end; sum(v) + 100t + length(v) end),
    push_loop = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); for i in 1:3; let v = v; push!(v, i * x[1]); end; end; sum(v) + length(v) end),
    push_branch = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); if x[1] > 0; let v = v; push!(v, 2.0); end; end; sum(v) + length(v) end),
    push_copy = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = copy(v); push!(v, 2.0); end; sum(v) + length(v) end),
    push_other = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let w = v; push!(w, 2.0); end; sum(v) + length(v) end),
    push_two = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v, w = v; push!(w, 2.0); push!(v, 1.0); end; sum(v) + length(v) end),
    push_twice = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; let v = v; push!(v, 2.0); end; end; sum(v) + length(v) end),
    helper = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; r11_longer!(v, 2.0); end; sum(v) + length(v) end),
    append = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; append!(v, x); end; sum(v) + length(v) end),
    sorted = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); push!(v, -7.0); let v = v; sort!(v); end; v[1] + 10v[3] + length(v) end),
    sorted_new = :(begin v = copy(x); let v = v; sort!(v); end; v[1] + 10v[3] end),
    uniq = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); push!(v, x[1]); let v = v; unique!(v); end; sum(v) + length(v) end),
    popped = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); t = let v = v; pop!(v); end; sum(v) + 10t + length(v) end),
    stored = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; v[1] = 9.0; end; sum(v) + length(v) end),
    stored_new = :(begin v = copy(x); let v = v; v[1] = 9.0; end; sum(v) + length(v) end),
    dotted = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; v .= 9.0; end; sum(v) + length(v) end),
    read = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); t = let v = v; sum(v) + v[2]; end; t + sum(v) end),
    renewed = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; v = [1.0]; push!(v, 2.0); end; sum(v) + length(v) end),
    exchanged = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); w = Float64[]; push!(w, 7.0); let v = w, w = v; push!(v, 1.0); push!(w, 2.0); push!(w, 3.0); end; sum(v) + 100sum(w) + length(v) end),
    dict = :(begin d = Dict(1 => x[1]); let d = d; d[2] = 5.0; end; d[1] + d[2] + length(d) end),
    set = :(begin d = Set([1, 2]); let d = d; push!(d, 7); end; length(d) + x[1] end),
    rows = :(begin rows = [2 .* x, 3 .* x]; let rows = rows; push!(rows, x); end; length(rows) + rows[1][1] end),
    rows_grown = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); let rows = rows; push!(rows, x); end; length(rows) + rows[2][1] end),
    rows_stored = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); let rows = rows; rows[1][1] = 9.0; end; rows[1][1] end),
    row = :(begin rows = Vector{Float64}[]; push!(rows, 2 .* x); let r = rows[1]; r[1] = 9.0; end; rows[1][1] end),
    held = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); st = (; v); let v = v; push!(v, 2.0); end; sum(st.v) + length(v) end),
    closure = :(begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); let v = v; f = t -> push!(v, t); f(2.0); end; sum(v) + length(v) end),
    number = :(begin n = 1; let n = n; n += 1; end; n + x[1] end),
    pi_in = :(begin c = pi; let c = c; c * x[1]; end end),
    fn = :(begin f = t -> 2t; let f = f; f(x[1]); end end),
    typ = :(begin T = Float64; let T = T; T(x[1]) + sum(zeros(T, 2)); end end),
    swap_helper = :(begin rows = [2 .* x, 3 .* x]; r11_swap!(rows); rows[1][2] + 10rows[2][2] end),
    scaled_writes = :(begin rows = [2 .* x, 3 .* x]; c = zeros(1); f = q -> begin c[1] += 1; sum(q) end; y = f.(rows); c[1] + y[1] + 10y[2] end),
    scaled_captured = :(begin rows = [2 .* x, 3 .* x]; c = [1.0]; f = q -> c[1] * sum(q); y = f.(rows); c[1] = 5.0; y[1] + 10y[2] end),
    scaled_writes_row = :(begin rows = [2 .* x, 3 .* x]; f = q -> begin q[1] = 9.0; sum(q) end; y = f.(rows); rows[1][1] + y[1] + 10y[2] end),
    kept_write = :(begin rows = [2 .* x, 3 .* x]; old = rows[1]; rows[1] = 5 .* x; old[2] = 7.0; old[2] + rows[1][2] + 10rows[2][1] end),
    view_write = :(begin rows = [2 .* x, 3 .* x]; w = view(rows, 1:2); w[1][1] = 9.0; rows[1][1] + w[2][1] end),
    spread_alias = :(begin a = copy(x); rows = [a, 3 .* x]; more = 1 .* rows; a[1] = 9.0; more[1][1] + rows[1][1] end),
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

runall(bodies, (:H, :P, :D), :r11a)
end

error("compare the verdicts with main")
