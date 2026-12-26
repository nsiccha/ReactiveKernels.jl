module GrowJax
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
@traceable two_rows(rows) = rows[1:2]
@traceable same_array(B) = B
@traceable grow_and_set!(rows, r) = begin push!(rows, r); rows[1][1] = 50.0; nothing end
@traceable held(B) = (; a = B[:, 1], b = B)
bodies = (
    h1_extend = :(v = copy(x); t = x[2:end]; append!(t, v); push!(v, 1.0); sum(t) + 10sum(v)),
    h2_range = :(v = copy(x); t = zeros(4); t[1:4] = v; push!(v, 1.0); sum(t) + 10sum(v)),
    h2b_dot = :(v = copy(x); t = zeros(4); t .= v; push!(v, 1.0); sum(t) + 10sum(v)),
    h3_set = :(v = copy(x); s = Set{Float64}(); union!(s, v); push!(v, 9.0); length(s) + sum(v)),
    h4_append_rows = :(more = [copy(x), 2 .* x]; rows = Vector{Float64}[]; append!(rows, more); push!(more, 3 .* x); length(rows) + 10length(more)),
    h5_comp_rows = :(rows = [copy(x), 2 .* x]; t = [q for q in rows]; push!(rows, 3 .* x); length(t) + 10length(rows)),
    h6_append_item = :(r = copy(x); more = [r]; rows = Vector{Float64}[]; append!(rows, more); push!(r, 1.0); sum(rows[1])),
    h7_comp_body = :(v = copy(x); rows = [v for i in 1:2]; push!(v, 1.0); sum(rows[1])),
    h7b_comp_list = :(v = Float64[]; push!(v, x[1]); rows = [v for i in 1:2]; push!(v, 1.0); sum(rows[1])),
    h8_comp_tuple = :(v = copy(x); rows = [(v, i) for i in 1:2]; push!(v, 1.0); sum(rows[1][1])),
    h9_dict = :(v = copy(x); d = Dict{Int,Vector{Float64}}(); d[1] = v; push!(v, 1.0); sum(d[1])),
    h10_dict_made = :(v = copy(x); d = Dict(1 => v); push!(v, 1.0); sum(d[1])),
    h11_vcat = :(v = copy(x); t = vcat(x, v); push!(t, 1.0); push!(v, 2.0); sum(t) + 10sum(v)),
    h12_collect = :(rows = [copy(x)]; t = collect(rows); push!(rows, 2 .* x); length(t) + 10length(rows)),
    h13_copy = :(rows = [copy(x)]; t = copy(rows); push!(rows, 2 .* x); length(t) + 10length(rows)),
    h14_nested = :(r = copy(x); more = [r]; t = [q for q in more]; push!(r, 1.0); sum(t[1])),
    h15_append_comp = :(v = copy(x); rows = Vector{Float64}[]; append!(rows, [v for i in 1:2]); push!(v, 1.0); sum(rows[1])),
    h16_self = :(v = copy(x); append!(v, v); push!(v, 1.0); sum(v)),
    h18_filtered = :(v = copy(x); rows = [q for q in [v, 2 .* x] if q[1] > 0]; push!(v, 1.0); sum(rows[1])),
    h19_loop = :(v = [1.0]; t = Float64[]; for k in 1:3; append!(t, v); push!(v, x[k]); end; sum(t) + 10sum(v)),
    h20_segments = :(v = Float64[]; t = Float64[]; for k in 1:4; push!(v, x[k]); if x[k] < 0; append!(t, v); v = Float64[]; end; end; append!(t, v); sum(t) + 10sum(v)),
    h22_map = :(v = copy(x); rows = map(i -> v, 1:2); push!(v, 1.0); sum(rows[1])),
    h23_range_rows = :(v = copy(x); rows = [zeros(4), zeros(4)]; rows[1:1] = [v]; push!(v, 1.0); sum(rows[1])),
    h24_get = :(v = copy(x); d = Dict{Int,Vector{Float64}}(); w = get!(d, 1, v); push!(v, 1.0); sum(d[1])),
    h25_dict_item = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); sum(d[1])),
    h26_row_grown = :(rows = [copy(x), 2 .* x]; w = rows[1]; push!(w, 1.0); sum(rows[1])),
    h27_row_direct = :(rows = [copy(x), 2 .* x]; push!(rows[1], 1.0); sum(rows[1])),
    h28_record_row = :(st = (; v = copy(x)); push!(st.v, 1.0); sum(st.v)),
    h29_push_many = :(v = copy(x); t = Float64[]; push!(t, v...); push!(v, 1.0); sum(t) + 10sum(v)),
    h30_union_rows = :(v = copy(x); rows = vcat([v], [2 .* x]); push!(v, 1.0); sum(rows[1])),
)
CASES = NamedTuple[]
for (name, body) in pairs(bodies)
    f = Symbol(:gv_, name)
    @eval @traceable $f(x) = $(Meta.isexpr(body, :toplevel) ? Expr(:block, body.args...) : body)
    k = @eval @kernel $(Symbol(:kgv_, name))(s::Float64, x::V) = begin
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
