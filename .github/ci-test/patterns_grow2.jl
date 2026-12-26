module Grow2Jax
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
@traceable two_rows(rows) = rows[1:2]
@traceable same_array(B) = B
@traceable grow_and_set!(rows, r) = begin push!(rows, r); rows[1][1] = 50.0; nothing end
@traceable held(B) = (; a = B[:, 1], b = B)
@traceable same_vector(v) = v
@traceable longer!(w) = begin push!(w, 1.0); nothing end
@traceable grown_row!(rows) = begin w = rows[1]; push!(w, 1.0); nothing end
bodies = (
    i1_entry = :(rows = [copy(x), 2 .* x]; w = rows[1]; push!(w, 1.0); sum(rows[1])),
    i2_entry_copied = :(rows = [copy(x), 2 .* x]; w = copy(rows[1]); push!(w, 1.0); sum(w) + 10sum(rows[1])),
    i3_loop = :(rows = [copy(x), 2 .* x]; for q in rows; push!(q, 1.0); end; sum(rows[1])),
    i4_loop_copied = :(rows = [copy(x), 2 .* x]; s = 0.0; for q in rows; v = copy(q); push!(v, 1.0); s += sum(v); end; s + sum(rows[1])),
    i5_field = :(st = (; v = copy(x), n = 2); w = st.v; push!(w, 1.0); sum(st.v)),
    i6_first = :(rows = [copy(x), 2 .* x]; push!(first(rows), 1.0); sum(rows[1])),
    i7_get = :(d = Dict{Int,Vector{Float64}}(); push!(get!(d, 1, Float64[]), x[1]); push!(get!(d, 1, Float64[]), x[2]); sum(d[1])),
    i8_get_named = :(d = Dict{Int,Vector{Float64}}(); v = get!(d, 1, Float64[]); push!(v, x[1]); sum(d[1])),
    i9_part_of_entry = :(rows = [copy(x), 2 .* x]; w = rows[1][2:3]; push!(w, 1.0); sum(w) + 10sum(rows[1])),
    i10_part_of_rows = :(rows = [copy(x), 2 .* x, 3 .* x]; t = rows[1:2]; push!(t, 4 .* x); length(t) + 10length(rows)),
    i11_indexed_part = :(rows = [copy(x), 2 .* x]; idx = [1, 3]; w = rows[2][idx]; push!(w, 1.0); sum(w) + 10sum(rows[2])),
    i12_grouped = :(d = Dict{Int,Vector{Float64}}(); for k in 1:4; g = k > 2 ? 1 : 2; haskey(d, g) || (d[g] = Float64[]); w = d[g]; push!(w, x[k]); end; sum(d[1]) + 10sum(d[2])),
    i13_other_name = :(v = copy(x); w = v; for k in 1:2; push!(w, 1.0); end; sum(v)),
    i14_other_name_in_loop = :(v = copy(x); s = 0.0; for k in 1:2; w = v; push!(w, 1.0); s += sum(w); end; sum(v) + 10s),
    i15_enumerated = :(rows = [copy(x), 2 .* x]; for (k, q) in enumerate(rows); push!(q, 1.0 * k); end; sum(rows[2])),
    i16_helper_grows = :(rows = [copy(x), 2 .* x]; w = rows[1]; longer!(w); sum(rows[1])),
    i17_helper_row = :(rows = [copy(x), 2 .* x]; grown_row!(rows); sum(rows[1])),
    i18_handed_back = :(v = copy(x); t = same_vector(v); push!(v, 1.0); sum(t)),
    i19_handed_back_grown = :(v = copy(x); t = same_vector(v); push!(t, 1.0); sum(v)),
    i20_kept_entries = :(rows = Vector{Float64}[]; for k in 1:3; w = x[1:k]; push!(w, 1.0); push!(rows, w); end; sum(rows[1]) + 10sum(rows[3])),
    i21_filtered_entry = :(rows = [copy(x), 2 .* x]; w = rows[1]; filter!(q -> q > 0, w); sum(rows[1])),
    i22_numbers_in_loop = :(s = 0.0; acc = Float64[]; for q in x; push!(acc, q); end; for q in acc; s += q; end; push!(acc, 1.0); s + sum(acc)),
    i23_pairs = :(rows = [(copy(x), 1), (2 .* x, 2)]; for (q, k) in rows; push!(q, 1.0 * k); end; sum(rows[2][1])),
    i24_split = :((a, b) = (copy(x), 2 .* x); push!(a, 1.0); sum(a) + 10sum(b)),
    i25_split_record = :(st = (; a = copy(x), b = 2 .* x); (; a, b) = st; push!(a, 1.0); sum(st.a)),
    i26_last_row = :(rows = [copy(x), 2 .* x]; w = rows[end]; push!(w, 1.0); sum(rows[2])),
    i27_in_a_branch = :(rows = [copy(x), 2 .* x]; w = rows[1]; if x[1] > 0; push!(w, 1.0); end; sum(rows[1])),
    i28_chosen = :(rows = [copy(x), 2 .* x]; w = x[1] > 0 ? rows[1] : rows[2]; push!(w, 1.0); sum(rows[1])),
    j1_map_block = :(v = copy(x); rows = map(1:2) do i; v; end; push!(v, 1.0); sum(rows[1])),
    j2_literal_loop = :(v = copy(x); w = 2 .* x; for q in [v, w]; push!(q, 1.0); end; sum(v)),
    j3_picked = :(v = copy(x); w = 2 .* x; rows = [q for q in (v, w)]; push!(w, 1.0); sum(rows[2])),
    j4_computed = :(rows = [copy(x), 2 .* x]; t = [2 .* q for q in rows]; push!(rows, 3 .* x); length(t) + 10length(rows) + sum(t[1])),
    j5_joined = :(rows = [copy(x)]; v = 2 .* x; rows = vcat(rows, [v]); push!(v, 1.0); sum(rows[2])),
    j6_joined_copy = :(rows = [copy(x)]; v = 2 .* x; rows = vcat(rows, [copy(v)]); push!(v, 1.0); sum(rows[2]) + 10sum(v)),
    j7_enumerated = :(v = copy(x); w = 2 .* x; for (k, q) in enumerate([v, w]); push!(q, 1.0 * k); end; sum(w)),
    j8_map_computed = :(v = copy(x); w = 2 .* x; rows = map(q -> 2 .* q, [v, w]); push!(v, 1.0); sum(rows[1]) + 10sum(v)),
    j9_map_same = :(v = copy(x); w = 2 .* x; rows = map(q -> q, [v, w]); push!(v, 1.0); sum(rows[1])),
    j10_pushed_sums = :(v = Float64[]; rows = Vector{Float64}[]; for k in 1:3; push!(v, x[k]); push!(rows, cumsum(v)); end; sum(rows[1]) + 10sum(rows[3])),
    j11_records = :(v = Float64[]; recs = @NamedTuple{a::Float64, n::Int}[]; for k in 1:3; push!(v, x[k]); push!(recs, (; a = sum(v), n = length(v))); end; recs[1].a + 10recs[3].n),
    j12_loop_reads = :(v = copy(x); s = 0.0; for q in (v, 2 .* x); s += sum(q); end; push!(v, 1.0); s + 10sum(v)),
    j13_joined_rows_grow = :(rows = [copy(x)]; more = [2 .* x]; both = vcat(rows, more); push!(rows, 3 .* x); length(both) + 10length(rows)),
    j14_joined_name = :(v = 2 .* x; rows = [copy(x)]; more = [v]; both = vcat(rows, more); push!(v, 1.0); sum(both[2])),
)
CASES = NamedTuple[]
for (name, body) in pairs(bodies)
    f = Symbol(:hv_, name)
    @eval @traceable $f(x) = $(Meta.isexpr(body, :toplevel) ? Expr(:block, body.args...) : body)
    k = @eval @kernel $(Symbol(:khv_, name))(s::Float64, x::V) = begin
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
