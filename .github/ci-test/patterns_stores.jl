module StoreFormsAll
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
@traceable sorted!(v) = begin sort!(v); nothing end
@traceable longer!(w) = begin push!(w, 1.0); nothing end
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
bodies = (
    own_loop = :(out = Float64[]; add!(i, q) = (for k in 1:2; push!(out, i * q * k); end); for k in 1:3; add!(k, x[k]); end; t = (; out); sum(t.out)),
    own_loop_written = :(v = copy(x); rows = [v, 2 .* x]; set!(t) = (for k in 1:2; v[k] = t; end); for k in 1:2; set!(50.0 * k); end; rows[1][1]),
    hidden_number = :(out = Float64[]; c = 2.0; add!(t) = push!(out, c * t); for c in 1:3; add!(x[c]); end; sum(out)),
    hidden_array = :(v = copy(x); rows = [v, 2 .* x]; set!(t) = (v[1] = t); let v = 2 .* x; set!(50.0 + v[1]); end; rows[1][1]),
    after_a_scope = :(v = copy(x); c = 50.0; rows = [v, 2 .* x]; set!(t) = (v[1] = c * t); s = 0.0; for c in 1:3; s += c; end; set!(s); rows[1][1]),
    after_a_scope_arrow = :(r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; s = 0.0; for q in 1:3; s += q; end; f(r); r[1][1] + s),
    arrow_sum = :(r = [copy(x), 2 .* x]; f = w -> begin s = 0.0; for q in w; s += q[1]; end; s end; f(r) + r[1][1]),
    arrow_writes_vector = :(v = copy(x); f = w -> begin w[1] = 9.0; nothing end; f(v); v[1]),
    arrow_own_copy = :(v = copy(x); f = w -> begin w = 2 .* w; w[1] = 9.0; sum(w) end; f(v) + v[1]),
    arrow_view = :(v = copy(x); f = w -> begin u = view(w, 1:2); u .= 0.0; nothing end; f(v); sum(v)),
    arrow_mapped = :(r = [copy(x), 2 .* x]; t = map(q -> sum(q) + q[1], r); sum(t) + r[1][1]),
    arrow_plain = :(r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; f(r); r[1][1]),
    arrow_entry = :(r = [copy(x)]; f = w -> begin for q in w; q[1] = 9.0; end; nothing end; f(r); r[1][1]),
    short_dotted = :(r = [copy(x)]; f(w) = begin for q in w; q .*= 2; end; nothing end; f(r); r[1][1]),
    loop_dotted = :(r = [copy(x)]; for q in r; q .*= 2; end; r[1][1]),
    let_dotted = :(r = [copy(x)]; let w = r; for q in w; q .*= 2; end; end; r[1][1]),
    arrow_scope = :(r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; s = 0.0; for q in 1:3; s += q; end; f(r); r[1][1] + s),
    arrow_other_scope = :(r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; s = 0.0; for z in 1:3; s += z; end; f(r); r[1][1] + s),
    own_copy = :(v = copy(x); f = w -> begin w = copy(w); w[1] = 9.0; sum(w) end; f(v) + v[1]),
    own_number = :(n = 3.0; f = t -> begin t += 1; t * 2 end; f(n) + n + x[1]),
    own_branch = :(v = copy(x); f = w -> begin if w[1] > 0; w = 2 .* w; end; sum(w) end; f(v) + v[1]),
    own_branch_written = :(v = copy(x); f = w -> begin if w[1] > 0; w = 2 .* w; end; w[1] = 9.0; sum(w) end; f(v) + v[1]),
    own_other_name = :(v = copy(x); f = w -> begin u = w; w = 2 .* w; u[1] = 9.0; sum(w) end; f(v) + v[1]),
    own_twice = :(v = copy(x); f = w -> begin w = copy(w); w[1] = 9.0; sum(w) end; f(v) + f(2 .* v) + v[1]),
    own_list = :(v = Float64[]; push!(v, x[1]); f = w -> begin w = copy(w); push!(w, 9.0); sum(w) end; f(v) + sum(v) + length(v)),
    own_updated = :(v = copy(x); f = w -> begin w .+= 1; sum(w) end; f(v) + v[1]),
    own_arrow = :(v = copy(x); f = w -> begin w = 2 .* w; w[1] = 9.0; sum(w) end; f(v) + v[1]),
    own_short = :(v = copy(x); f(w) = begin w = 2 .* w; w[1] = 9.0; sum(w) end; f(v) + v[1]),
    own_other = :(v = copy(x); f = w -> begin u = 2 .* w; u[1] = 9.0; sum(u) end; f(v) + v[1]),
    own_input = :(f = w -> begin w = 2 .* w; w[1] = 9.0; sum(w) end; f(x) + x[1]),
    own_after = :(v = copy(x); f = w -> begin w[1] = 7.0; w = 2 .* w; w[1] = 9.0; sum(w) end; f(v) + v[1]),
    zip_dotted = :(t = 0.0; for (p, q) in zip(x, 2 .* x); t += p * q; end; t),
    zip_dotted_push = :(b = Float64[]; for (p, q) in zip(x, 2 .* x); push!(b, p * q); end; sum(b)),
    zip_dotted_record = :(b = Float64[]; for (p, q) in zip(x, 2 .* x); push!(b, p * q); end; t = (; b); sum(t.b)),
    zip_named_record = :(b = Float64[]; y = 2 .* x; for (p, q) in zip(x, y); push!(b, p * q); end; t = (; b); sum(t.b)),
    each_dotted = :(t = 0.0; for q in 2 .* x; t += q; end; t),
    enum_dotted = :(b = Float64[]; for (i, q) in enumerate(2 .* x); push!(b, i * q); end; sum(b)),
    get_new = :(d = Dict{Int,Vector{Float64}}(); w = get!(d, 1, copy(x)); w[1] = 50.0; d[1][1]),
    get_given = :(v = copy(x); d = Dict{Int,Vector{Float64}}(); get!(d, 1, v); v[1] = 50.0; d[1][1]),
    dict_of_zip = :(v = copy(x); d = Dict(zip([1, 2], [v, 2 .* x])); v[1] = 50.0; d[1][1]),
    dict_of_pairs = :(v = copy(x); d = Dict([(1, v), (2, 2 .* x)]); v[1] = 50.0; d[1][1]),
    dict_of_arrows = :(v = copy(x); d = Dict(1 => v, 2 => 2 .* x); v[1] = 50.0; d[1][1]),
    collected_zip = :(v = copy(x); ps = collect(zip([1, 2], [v, 2 .* x])); v[1] = 50.0; ps[1][2][1]),
    nested_write = :(v = copy(x); g = [[copy(x)], [2 .* x]]; g[1][1] = v; v[1] = 50.0; g[1][1][1]),
    values_loop = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); for q in values(d); q[1] = 50.0; end; d[1][1]),
    pairs_loop = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); for (k, q) in d; q[1] = 50.0; end; d[1][1]),
    dict_put = :(v = copy(x); d = Dict{Int,Vector{Float64}}(); d[1] = v; v[1] = 50.0; d[1][1]),
    closure_held = :(v = copy(x); st = (; v = v); set!(t) = (v[1] = t); set!(50.0); st.v[1]),
    short_rows = :(v = copy(x); rows = [v, 2 .* x]; set!(t) = (v[1] = t); set!(50.0); rows[1][1]),
    arrow_rows = :(v = copy(x); rows = [v, 2 .* x]; set! = t -> (v[1] = t); set!(50.0); rows[1][1]),
    short_alone = :(v = copy(x); set!(t) = (v[1] = t); set!(50.0); v[1]),
    short_late = :(v = copy(x); set!(t) = (v[1] = t); rows = [v, 2 .* x]; set!(50.0); rows[1][1]),
    short_puts = :(rows = Vector{Float64}[]; add!(q) = push!(rows, q); a = copy(x); add!(a); a[1] = 50.0; rows[1][1]),
    short_puts_read = :(rows = Vector{Float64}[]; add!(q) = push!(rows, q); a = copy(x); add!(a); add!(2 .* a); sum(a) + sum(rows[2])),
    short_loop = :(out = Float64[]; add!(i, q) = push!(out, i * q); for i in 1:3; add!(i, x[i]); end; t = (; out); sum(t.out)),
    short_reads = :(v = copy(x); f(t) = v[1] * t; a = f(2.0); v[1] = 50.0; a + f(2.0)),
    short_twice = :(n = [0.0]; tick!() = (n[1] += 1.0); tick!(); tick!(); n[1]),
    sorted = :(v = copy(x); w = sort!(v); w[1] = 50.0; v[1]),
    sorted_rows = :(v = copy(x); rows = [v, 2 .* x]; sort!(v); rows[1][1]),
    reversed_rows = :(v = copy(x); rows = [v, 2 .* x]; reverse!(v); rows[1][1]),
    filled_rows = :(v = copy(x); rows = [v, 2 .* x]; fill!(v, 3.0); rows[1][1]),
    copied_rows = :(v = copy(x); rows = [v, 2 .* x]; copyto!(v, 5 .* x); rows[1][1]),
    helper_sorts = :(v = copy(x); sorted!(v); v[1]),
    helper_sorts_rows = :(v = copy(x); rows = [v, 2 .* x]; sorted!(v); rows[1][1]),
    helper_grows = :(v = copy(x); longer!(v); sum(v)),
    helper_grows_rows = :(v = copy(x); rows = [v]; longer!(v); sum(rows[1])),
    helper_grows_list = :(v = Float64[]; longer!(v); longer!(v); sum(v)),
    entry_changed_key = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); d[2] = 2 .* x; k = 1; w = d[k]; k = 2; w[1] = 50.0; d[1][1]),
    grown_short = :(v = Float64[]; st = (; v = v); add!(t) = push!(v, t); add!(x[1]); sum(st.v) + length(v)),
    grown_arrow = :(v = Float64[]; st = (; v = v); add! = t -> push!(v, t); add!(x[1]); sum(st.v) + length(v)),
    grown_changed_key = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); k = 1; w = d[k]; push!(w, 1.0); k = 2; d[k] = w; sum(d[1])),
    grown_same_key = :(d = Dict{Int,Vector{Float64}}(); g = [1, 1]; d[1] = copy(x); k = 1; w = d[g[k]]; push!(w, 1.0); d[g[k]] = w; sum(d[1])),
    grown_moved_key = :(d = Dict{Int,Vector{Float64}}(); g = [1, 1]; d[1] = copy(x); k = 1; w = d[g[k]]; push!(w, 1.0); g[1] = 2; d[g[k]] = w; sum(d[1])),
)
cases = NamedTuple[]
for (name, body) in pairs(bodies)
    body = Expr(:block, body.args...); f = Symbol(:sf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:ksf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
        push!(cases, (; name, kernel = k, src = jax_source(k; have = (:s, :x), want = :total, data = (:x,))))
    catch err
        println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
    end
end
for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, X), grad = false, prepare = true) for c in cases]))
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, X)
    println("VERDICT ", c.name, " ", haskey(got, :value) ? (isapprox(got.value, native) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 160))")
end
end
error("compare the verdicts with main")
