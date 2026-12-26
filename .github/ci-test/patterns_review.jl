module ReviewJax
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
@traceable two_rows(rows) = rows[1:2]
@traceable same_array(B) = B
@traceable grow_and_set!(rows, r) = begin push!(rows, r); rows[1][1] = 50.0; nothing end
@traceable held(B) = (; a = B[:, 1], b = B)
bodies = (
    r1a_index = :(rows = [copy(x), 2 .* x, 3 .* x]; t = two_rows(rows)[1]; t[1] = 50.0; rows[1][1]),
    r1b_split = :(rows = [copy(x), 2 .* x, 3 .* x]; (t, u) = two_rows(rows); t[1] = 50.0; rows[1][1]),
    r1c_split_other = :(rows = [copy(x), 2 .* x, 3 .* x]; (t, u) = two_rows(rows); rows[1][1] = 50.0; t[1]),
    r1d_named = :(rows = [copy(x), 2 .* x, 3 .* x]; s = two_rows(rows); t = s[1]; t[1] = 50.0; rows[1][1]),
    r1e_inline = :(rows = [copy(x), 2 .* x, 3 .* x]; s = rows[1:2]; t = s[1]; rows[1][1] = 50.0; t[1]),
    r2a_append = :(r = copy(x); rows = Vector{Float64}[]; append!(rows, [r]); r[1] = 50.0; rows[1][1]),
    r2b_vcat = :(r = copy(x); s = 2 .* x; rows = vcat([r], [s]); r[1] = 50.0; rows[1][1]),
    r2c_comp = :(r = copy(x); s = 2 .* x; rows = [q for q in [r, s]]; r[1] = 50.0; rows[1][1]),
    r2d_back = :(r = copy(x); s = 2 .* x; rows = vcat([r], [s]); rows[1][1] = 50.0; r[1]),
    r2e_fresh = :(rows = Vector{Float64}[]; append!(rows, [copy(x), 2 .* x]); rows[1][1] = 50.0; rows[1][1] + rows[2][1]),
    r3a_named = :(A = ones(2, 2); B = ones(2, 2); B .*= x[2]; recs = [(; m = A), (; m = 2 .* A)]; recs[1] = (; m = B); B[1, 1] = 50.0; recs[1].m[1, 1]),
    r3b_rows = :(recs = [(; m = x[1], n = 2.0), (; m = x[2], n = 3.0)]; recs[1] = (; m = 7.0, n = 1.0); recs[1].m + recs[2].n),
    r4a_reshape = :(v = copy(x); M = reshape(v, 2, 2); t = M[:, 1]; v[1] = 50.0; t[1] + v[1]),
    r4b_helper = :(B = ones(2, 2); B .*= x[2]; C = same_array(B); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    r4c_float = :(B = ones(2, 2); B .*= x[2]; C = float(B); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    r4d_vec = :(B = ones(2, 2); B .*= x[2]; w = vec(B); t = w[1:2]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    r5_grow = :(rows = [zeros(4) for k in 1:2]; grow_and_set!(rows, copy(x)); rows[1][1]),
    r6_record = :(v = copy(x); st = (; v); push!(v, 1.0); sum(st.v)),
    r6b_tuple = :(v = copy(x); st = (v, 1.0); push!(v, 1.0); sum(st[1]) + sum(v)),
    r5b_pushed = :(rows = [zeros(4) for k in 1:2]; y = copy(x); push!(rows, y); rows[3][1] = 50.0; y[1]),
    r5c_back = :(rows = [zeros(4) for k in 1:2]; y = copy(x); push!(rows, y); y[1] = 50.0; rows[3][1]),
    r5d_other = :(a = zeros(4); rows = [a, copy(x)]; grow_and_set!(rows, copy(x)); a[1]),
    r6c_unread = :(v = copy(x); st = (; v); t = sum(st.v); push!(v, 1.0); t + sum(v)),
    r6d_list = :(v = Float64[]; push!(v, x[1]); st = (; v); push!(v, 1.0); sum(st.v)),
    r6e_rows = :(v = Float64[]; push!(v, x[1]); rows = [v]; push!(v, 1.0); sum(rows[1])),
    r6f_nested = :(v = copy(x); st = (; a = (; v), b = 1.0); push!(v, 1.0); sum(st.a.v)),
    r4e_ok = :(v = copy(x); M = reshape(v, 2, 2); t = M[:, 1]; w = sum(t); v[1] = 50.0; w + v[1]),
    r1f_fresh = :(rows = [copy(x), 2 .* x, 3 .* x]; t = copy(two_rows(rows)[1]); t[1] = 50.0; rows[1][1]),
    r6g_pushed = :(rows = Vector{Float64}[]; v = Float64[]; push!(v, x[1]); push!(rows, v); push!(v, 2.0); sum(rows[1])),
    r6h_put = :(rows = [zeros(4) for k in 1:2]; v = copy(x); rows[1] = v; push!(v, 1.0); sum(rows[1])),
    r6i_pushed = :(rows = [zeros(4) for k in 1:2]; v = copy(x); push!(rows, v); push!(v, 1.0); sum(rows[3])),
    r6j_loop = :(rows = Vector{Float64}[]; for k in 1:3; v = copy(x); push!(v, 1.0 * k); push!(rows, v); end; sum(rows[1]) + rows[3][5]),
    r9a_fill = :(rows = fill(copy(x), 2); rows[1][1] = 50.0; rows[2][1] + 10rows[1][1]),
    r9b_named = :(r = copy(x); rows = fill(r, 2); r[1] = 50.0; rows[2][1]),
    r9c_read = :(rows = fill(copy(x), 2); rows[2][1] + 10rows[1][1]),
    r9d_repeat = :(rows = repeat([copy(x)], 2); rows[1][1] = 50.0; rows[2][1]),
    r9e_other = :(rows = fill(copy(x), 2); rows[1] = 2 .* x; rows[1][1] = 50.0; rows[2][1]),
    r9f_push = :(rows = fill(copy(x), 2); push!(rows, 2 .* x); rows[1][1] = 50.0; rows[2][1] + rows[3][1]),
    g1_holder = :(a = copy(x); rows = [zeros(4) for k in 1:2]; rows[1] = a; push!(rows, 2 .* x); sum(rows[3]) + rows[1][1]),
    g2_loop = :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:3; push!(v, x[k]); push!(rows, v); end; sum(rows[1])),
    g3_segments = :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:4; if x[k] < 0; push!(rows, v); v = Float64[]; end; push!(v, x[k]); end; push!(rows, v); sum(rows[1]) + 10sum(rows[2])),
    g4_maybe = :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:4; if x[k] < 0; v = Float64[]; end; push!(v, x[k]); push!(rows, v); end; sum(rows[1])),
    g5_copied = :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:3; push!(v, x[k]); push!(rows, copy(v)); end; sum(rows[1])),
    g6_alias = :(v = Float64[]; push!(v, x[1]); w = v; st = (; v); push!(w, 1.0); sum(st.v)),
    g7_filter = :(v = copy(x); st = (; v); filter!(q -> q > 0, v); sum(st.v)),
    g8_stored = :(v = Float64[]; push!(v, x[1]); st = (; v); v[1] = 50.0; sum(st.v)),
    g9_sums = :(v = Float64[]; for q in x; push!(v, q); end; st = (; a = sum(v), b = 2 .* v); push!(v, 1.0); st.a + sum(st.b) + sum(v)),
    c1_closure = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; g = () -> rows[1][1]; r[1] = 50.0; g() + 10r[2]),
    c2_stacked = :(r = copy(x); rows = [r, 2 .* x]; g = () -> rows[1][1]; r[1] = 50.0; g() + 10r[2]),
    c3_itself = :(r = copy(x); g = () -> r[1]; r[1] = 50.0; g() + 10r[2]),
    c4_view = :(B = copy(reshape(x, 2, 2)); t = view(B, :, 1); g = () -> t[1]; B[1, 1] = 50.0; g() + B[1, 1]),
    r7_held = :(B = ones(2, 2); B .*= x[2]; o = held(B); B[1, 1] = 50.0; o.a[1]),
)
CASES = NamedTuple[]
for (name, body) in pairs(bodies)
    f = Symbol(:rv_, name)
    @eval @traceable $f(x) = $(Meta.isexpr(body, :toplevel) ? Expr(:block, body.args...) : body)
    k = @eval @kernel $(Symbol(:krv_, name))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
    end
    try
        src = jax_source(k; have = (:s, :x), want = :total, data = (:x,))
        push!(CASES, (; name, kernel = k, src))
    catch err
        println("VERDICT ", name, err isa JAXEmissionError ? " refused: " : " CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 260))
    end
end
if !isempty(CASES)
    gots = rk_jax_evaluate_cases([(; c.src, args = (2.0, X), grad = false, prepare = true) for c in CASES])
    for (c, got) in zip(CASES, gots)
        native = prepare(c.kernel; want = :total)(2.0, X)
        println("VERDICT ", c.name, haskey(got, :value) ? (isapprox(got.value, native; rtol = 1e-10) ? " right" : " WRONG $(got.value) for $native") : " raises $(got)")
        haskey(got, :value) && !isapprox(got.value, native; rtol = 1e-10) && println(match(r"(?s)def prepare_data.*?return[^\n]*", c.src.text))
    end
end
end
error("compare the verdicts with main")
